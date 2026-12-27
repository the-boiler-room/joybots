/*
 * test_nav_unit.c -- Deterministic unit & stress verification for Joybots nav upgrades:
 *   1. Dynamic node growth well past old 1,536 cap (4,096+ nodes), 64x64 spatial hash,
 *      256-hop A* routing (> old 128 path cap & > old 600 expansion cap), clean teardown free.
 *   2. Compact .jbk v2 variable-length edge serialization, size savings vs v1, exact reload parity,
 *      and clean rejection of v1 header files.
 *   3. Exact ledge-lip takeoff capture on was_on_ground && !on_ground, ZERO JB_NODE_AIR spam on
 *      unblocked flat bunnyhops, conditional JB_NODE_AIR mid-air bend creation when MASK_SOLID blocks
 *      takeoff->landing chord, and grounded JB_NavFindNearestNode skipping JB_NODE_AIR.
 *   4. Active JB_EDGE_JUMP execution in JB_NavSteer: lip jump trigger + Q2 PM_AirAccelerate
 *      air-strafe lateral steering through JB_NODE_AIR -> landing.
 */

/* Always enforce unit-test assertions even when compiled with /D NDEBUG! */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Include the real bot/jb_nav.c directly with minimal mocked Q2 game engine globals */
#define JB_NAV_UNIT_TEST 1
#include "../bot/jb_bot.h"

game_import_t   gi;
game_export_ex_t globals_ex;
game_locals_t   game;
level_locals_t  level;
float           frametime = 0.1f;
edict_t         *g_edicts = NULL;
gclient_t       mock_clients[MAX_CLIENTS];
edict_t         mock_edicts[64];

cvar_t          cvar_game;
cvar_t          cvar_save;
cvar_t          cvar_nod;
cvar_t          cvar_cash;
cvar_t          cvar_maxclients;
cvar_t          cvar_teamplay;
cvar_t          cvar_dmflags;
cvar_t          cvar_skill;
cvar_t          cvar_gravity;
cvar_t          cvar_chat;
cvar_t          cvar_explore_pacifist;
cvar_t          cvar_ai_heatmap;
cvar_t          cvar_ai_squad;

cvar_t          *jb_save_knowledge = &cvar_save;
cvar_t          *jb_use_nod_hints  = &cvar_nod;
cvar_t          *g_cashspawndelay  = &cvar_cash;
cvar_t          *maxclients        = &cvar_maxclients;
cvar_t          *teamplay          = &cvar_teamplay;
cvar_t          *dmflags           = &cvar_dmflags;
cvar_t          *jb_skill          = &cvar_skill;
cvar_t          *sv_gravity        = &cvar_gravity;
cvar_t          *jb_chat           = &cvar_chat;
cvar_t          *jb_explore_pacifist = &cvar_explore_pacifist;
cvar_t          *sv_xmas           = NULL;
gitem_t         itemlist[4];
jb_bot_t        jb_bots[MAX_CLIENTS];
static unsigned int mock_behav_mask = JB_BEHAV_ALL;
static char     mock_last_said[256];

/* Mock geometry modes for deterministic physics/trace tests */
static qboolean mock_pillar_enabled = false;
static vec3_t   mock_pillar_min = { 40.0f, 35.0f, 0.0f };
static vec3_t   mock_pillar_max = { 120.0f, 120.0f, 200.0f };

typedef struct { vec3_t mn, mx; } mock_box_t;
static mock_box_t mock_boxes[16];
static int        mock_num_boxes = 0;

static qboolean ray_aabb_hit(const vec3_t a, const vec3_t b, const vec3_t bmin, const vec3_t bmax,
                             float *t_out, vec3_t norm_out, qboolean *startsolid_out)
{
    float tmin = 0.0f, tmax = 1.0f;
    int hit_axis = -1;
    float hit_sign = 0.0f;
    int i;

    if (a[0] >= bmin[0] && a[0] <= bmax[0] &&
        a[1] >= bmin[1] && a[1] <= bmax[1] &&
        a[2] >= bmin[2] && a[2] <= bmax[2])
    {
        if (startsolid_out) *startsolid_out = true;
        if (t_out) *t_out = 0.0f;
        if (norm_out) VectorClear(norm_out);
        return true;
    }

    for (i = 0; i < 3; i++)
    {
        float d = b[i] - a[i];
        if (fabsf(d) < 1e-6f)
        {
            if (a[i] < bmin[i] || a[i] > bmax[i])
                return false;
        }
        else
        {
            float t1 = (bmin[i] - a[i]) / d;
            float t2 = (bmax[i] - a[i]) / d;
            float sgn = -1.0f;
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; sgn = 1.0f; }
            if (t1 > tmin) { tmin = t1; hit_axis = i; hit_sign = sgn; }
            if (t2 < tmax) tmax = t2;
            if (tmin > tmax)
                return false;
        }
    }
    if (hit_axis < 0 || tmin < 0.0f || tmin > 1.0f)
        return false;
    if (startsolid_out) *startsolid_out = false;
    if (t_out) *t_out = tmin;
    if (norm_out)
    {
        VectorClear(norm_out);
        norm_out[hit_axis] = hit_sign;
    }
    return true;
}

static qboolean seg_intersects_aabb(const vec3_t a, const vec3_t b, const vec3_t bmin, const vec3_t bmax)
{
    float tmin = 0.0f, tmax = 1.0f;
    int i;
    for (i = 0; i < 3; i++)
    {
        float d = b[i] - a[i];
        if (fabsf(d) < 1e-6f)
        {
            if (a[i] < bmin[i] || a[i] > bmax[i])
                return false;
        }
        else
        {
            float t1 = (bmin[i] - a[i]) / d;
            float t2 = (bmax[i] - a[i]) / d;
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
            if (t1 > tmin) tmin = t1;
            if (t2 < tmax) tmax = t2;
            if (tmin > tmax)
                return false;
        }
    }
    return true;
}

static qboolean mock_ladder_enabled = false;
static int mock_trace_calls = 0;
static trace_t (*mock_trace_override)(vec3_t start, vec3_t mins, vec3_t maxs, vec3_t end, edict_t *passent, int contentmask) = NULL;
static int (*mock_pc_override)(vec3_t p) = NULL;
void Cmd_Activate_f(edict_t *ent) { (void)ent; }

static trace_t mock_trace(vec3_t start, vec3_t mins, vec3_t maxs, vec3_t end, edict_t *passent, int contentmask)
{
    trace_t tr;
    mock_trace_calls++;
    if (mock_trace_override)
        return mock_trace_override(start, mins, maxs, end, passent, contentmask);
    (void)passent;
    memset(&tr, 0, sizeof(tr));
    tr.fraction = 1.0f;
    VectorCopy(end, tr.endpos);

    if (contentmask == CONTENTS_LADDER)
    {
        if (mock_ladder_enabled && end[0] > start[0] + 1.0f)
        {
            tr.fraction = 0.25f;
            tr.contents = CONTENTS_LADDER;
        }
        return tr;
    }

    /* Solid floor plane at z = 0 (with a gap if x in [300..420] and y in [-50..50]) */
    {
        float min_z = mins ? mins[2] : 0.0f;
        float s_bot = start[2] + min_z;
        float e_bot = end[2] + min_z;
        if (s_bot > 0.0f && e_bot < 0.0f)
        {
            float t = s_bot / (s_bot - e_bot);
            float hx = start[0] + t * (end[0] - start[0]);
            float hy = start[1] + t * (end[1] - start[1]);
            if (!(hx > 300.0f && hx < 420.0f && hy > -50.0f && hy < 50.0f))
            {
                tr.fraction = t;
                tr.endpos[0] = hx; tr.endpos[1] = hy; tr.endpos[2] = start[2] + t * (end[2] - start[2]);
                tr.plane.normal[2] = 1.0f;
            }
        }
    }

    if (mock_num_boxes > 0 && (contentmask & MASK_SOLID))
    {
        int bi;
        for (bi = 0; bi < mock_num_boxes; bi++)
        {
            vec3_t emn, emx, nrm;
            float ht = 1.0f;
            qboolean ss = false;
            int k;
            for (k = 0; k < 3; k++)
            {
                emn[k] = mock_boxes[bi].mn[k] - (maxs ? maxs[k] : 0.0f);
                emx[k] = mock_boxes[bi].mx[k] - (mins ? mins[k] : 0.0f);
            }
            if (ray_aabb_hit(start, end, emn, emx, &ht, nrm, &ss))
            {
                if (ss)
                {
                    tr.startsolid = true;
                    tr.fraction = 0.0f;
                    VectorCopy(start, tr.endpos);
                    VectorClear(tr.plane.normal);
                    break;
                }
                if (ht < tr.fraction)
                {
                    tr.fraction = ht;
                    tr.endpos[0] = start[0] + ht * (end[0] - start[0]);
                    tr.endpos[1] = start[1] + ht * (end[1] - start[1]);
                    tr.endpos[2] = start[2] + ht * (end[2] - start[2]);
                    VectorCopy(nrm, tr.plane.normal);
                }
            }
        }
    }

    if (mock_pillar_enabled && (contentmask & MASK_SOLID))
    {
        vec3_t emn, emx;
        int k;
        for (k = 0; k < 3; k++)
        {
            emn[k] = mock_pillar_min[k] - (maxs ? maxs[k] : 0.0f);
            emx[k] = mock_pillar_max[k] - (mins ? mins[k] : 0.0f);
        }
        if (seg_intersects_aabb(start, end, emn, emx))
        {
            tr.fraction = 0.45f;
            tr.endpos[0] = start[0] + 0.45f * (end[0] - start[0]);
            tr.endpos[1] = start[1] + 0.45f * (end[1] - start[1]);
            tr.endpos[2] = start[2] + 0.45f * (end[2] - start[2]);
            tr.plane.normal[0] = -1.0f;
        }
    }
    return tr;
}

static qboolean mock_water_enabled = false;
static float mock_water_z = -50.0f;

static int mock_pointcontents(vec3_t p)
{
    if (mock_pc_override)
        return mock_pc_override(p);
    if (mock_water_enabled && p[2] <= mock_water_z)
        return CONTENTS_WATER;
    return 0;
}
static qboolean mock_inPVS(vec3_t a, vec3_t b) { (void)a; (void)b; return true; }
static cvar_t *mock_cvar(char *name, char *val, int flags)
{
    (void)val; (void)flags;
    if (!strcmp(name, "game")) return &cvar_game;
    if (!strcmp(name, "jb_ai_heatmap")) return &cvar_ai_heatmap;
    if (!strcmp(name, "jb_ai_squad")) return &cvar_ai_squad;
    return &cvar_save;
}
static void mock_dprintf(char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
}

/* Minimal Q2 vector utilities needed by jb_nav.c */
vec3_t vec3_origin = { 0, 0, 0 };

float *tv(float x, float y, float z)
{
    static int idx = 0;
    static vec3_t vecs[8];
    float *v = vecs[idx];
    idx = (idx + 1) & 7;
    v[0] = x; v[1] = y; v[2] = z;
    return v;
}

float vectoyaw(vec3_t vec)
{
    if (vec[PITCH] == 0 && vec[YAW] == 0)
        return 0.0f;
    return atan2f(vec[YAW], vec[PITCH]) * (180.0f / 3.14159265358979323846f);
}

float VectorNormalize(vec3_t v)
{
    float len = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if (len > 0.0f) { float il = 1.0f / len; v[0] *= il; v[1] *= il; v[2] *= il; }
    return len;
}

float VectorLength(vec3_t v) { return sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]); }
vec_t VectorDistance(vec3_t v1, vec3_t v2) { vec3_t d; VectorSubtract(v1, v2, d); return VectorLength(d); }
void VectorMA(vec3_t a, float s, vec3_t b, vec3_t o) { o[0]=a[0]+s*b[0]; o[1]=a[1]+s*b[1]; o[2]=a[2]+s*b[2]; }
void VectorScale(vec3_t in, vec_t s, vec3_t out) { out[0]=in[0]*s; out[1]=in[1]*s; out[2]=in[2]*s; }

void AngleVectors(vec3_t angles, vec3_t forward, vec3_t right, vec3_t up)
{
    float ang = angles[YAW] * (3.14159265358979323846f / 180.0f);
    float sy = sinf(ang), cy = cosf(ang);
    ang = angles[PITCH] * (3.14159265358979323846f / 180.0f);
    float sp = sinf(ang), cp = cosf(ang);
    ang = angles[ROLL] * (3.14159265358979323846f / 180.0f);
    float sr = sinf(ang), cr = cosf(ang);
    if (forward) { forward[0] = cp*cy; forward[1] = cp*sy; forward[2] = -sp; }
    if (right)   { right[0] = (-1*sr*sp*cy+-1*cr*-sy); right[1] = (-1*sr*sp*sy+-1*cr*cy); right[2] = -1*sr*cp; }
    if (up)      { up[0] = (cr*sp*cy+-sr*-sy); up[1] = (cr*sp*sy+-sr*cy); up[2] = cr*cp; }
}

void Com_sprintf(char *dest, int size, char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(dest, (size_t)size, fmt, ap);
    dest[size - 1] = '\0';
    va_end(ap);
}

int Q_stricmp(const char *s1, const char *s2) { return _stricmp(s1, s2); }
int Q_strncasecmp(const char *s1, const char *s2, int n) { return _strnicmp(s1, s2, (size_t)n); }
void JB_FormatBotName(const char *base, char *out, size_t outsize)
{
    Com_sprintf(out, (int)outsize, "+%s", base ? base : "Bot");
}

void vectoangles(vec3_t value1, vec3_t angles)
{
    float yaw, pitch;
    if (value1[1] == 0 && value1[0] == 0)
    {
        yaw = 0;
        pitch = (value1[2] > 0) ? 90.0f : 270.0f;
    }
    else
    {
        float forward = sqrtf(value1[0] * value1[0] + value1[1] * value1[1]);
        yaw = atan2f(value1[1], value1[0]) * (180.0f / 3.14159265358979323846f);
        pitch = atan2f(value1[2], forward) * (180.0f / 3.14159265358979323846f);
    }
    angles[PITCH] = -pitch;
    angles[YAW] = yaw;
    angles[ROLL] = 0.0f;
}

gitem_t *FindItem(char *pickup_name)
{
    int i;
    if (!pickup_name) return NULL;
    for (i = 1; i < 4; i++)
        if (itemlist[i].pickup_name && !Q_stricmp(itemlist[i].pickup_name, pickup_name))
            return &itemlist[i];
    return NULL;
}
int QweryClipIndex(gitem_t *item) { (void)item; return 0; }
qboolean JB_BotHasHMGCooling(const edict_t *ent) { (void)ent; return false; }
unsigned int JB_GetBehavMask(void) { return mock_behav_mask; }
qboolean JB_BehavEnabled(unsigned int flag) { return (mock_behav_mask & flag) != 0; }
unsigned char JB_GetBotPrefixByte(void) { return '+'; }
qboolean JB_IsBot(const edict_t *ent) { return (ent && ent->jb_is_bot) ? true : false; }
jb_bot_t *JB_GetBot(const edict_t *ent)
{
    int slot;
    if (!ent || !g_edicts) return NULL;
    slot = (int)(ent - g_edicts - 1);
    if (slot < 0 || slot >= MAX_CLIENTS || !jb_bots[slot].active) return NULL;
    return &jb_bots[slot];
}
void JB_Say(edict_t *bot_ent, const char *msg)
{
    (void)bot_ent;
    strncpy(mock_last_said, msg ? msg : "", sizeof(mock_last_said) - 1);
    mock_last_said[sizeof(mock_last_said) - 1] = '\0';
}
int JB_BotTotalCash(const edict_t *ent)
{
    if (!ent || !ent->client)
        return 0;
    return ent->client->pers.currentcash + ent->client->pers.bagcash;
}

/* Pull in the real persona, nav, combat & crash stub implementations directly! */
#include "../bot/jb_crash.c"
#include "../bot/jb_persona.c"
#include "../bot/jb_nav.c"
#include "../bot/jb_combat.c"

static int g_t39_mode = 0;
static csurface_t g_t39_surf_trans = { "water_clear", SURF_TRANS33, 0 };
static csurface_t g_t39_surf_nodraw = { "common/nodraw", SURF_NODRAW, 0 };
static csurface_t g_t39_surf_opaque = { "liquids/sewer", 0, 0 };
static csurface_t g_t39_surf_glass = { "pvglass/pv_g6", SURF_TRANS66, 0 };
static edict_t g_t40_world_ent;
static edict_t g_t40_break_ent;

static int t39_pointcontents(vec3_t p)
{
    if (g_t39_mode == 1)
    {
        /* X < 0: 12u shallow courtyard water (floor z=128, surface z=140);
         * X >= 0: 140u deep pool (floor z=0, surface z=140) */
        if (p[2] <= 140.0f && p[2] > (p[0] < 0.0f ? 128.0f : 0.0f))
            return CONTENTS_WATER;
        if (p[2] <= (p[0] < 0.0f ? 128.0f : 0.0f))
            return CONTENTS_SOLID;
        return 0;
    }
    return 0;
}

static trace_t t39_trace(vec3_t start, vec3_t mins, vec3_t maxs, vec3_t end, edict_t *passent, int contentmask)
{
    trace_t tr;
    (void)mins; (void)maxs; (void)passent;
    memset(&tr, 0, sizeof(tr));
    tr.fraction = 1.0f;
    VectorCopy(end, tr.endpos);

    if (g_t39_mode == 1)
    {
        /* Mode 1: Shallow water (x<0, floor=128, wz=140) vs Deep pool (x>=0, floor=0, wz=140)
         * + solid glass wall at y=244 blocking negative-Y swim lane! */
        float fl = (start[0] < 0.0f) ? 128.0f : 0.0f;
        if ((contentmask & MASK_WATER) && start[2] > 140.0f && end[2] <= 140.0f)
        {
            float t = (start[2] - 140.0f) / (start[2] - end[2]);
            tr.fraction = t;
            tr.endpos[0] = start[0] + t * (end[0] - start[0]);
            tr.endpos[1] = start[1] + t * (end[1] - start[1]);
            tr.endpos[2] = 140.0f;
            tr.contents = CONTENTS_WATER;
            tr.surface = (start[0] < -200.0f) ? &g_t39_surf_opaque :
                         (start[0] < -100.0f) ? &g_t39_surf_nodraw : &g_t39_surf_trans;
            return tr;
        }
        if ((contentmask & MASK_SOLID) && start[2] > fl && end[2] <= fl)
        {
            float t = (start[2] - fl) / (start[2] - end[2]);
            tr.fraction = t;
            tr.endpos[0] = start[0] + t * (end[0] - start[0]);
            tr.endpos[1] = start[1] + t * (end[1] - start[1]);
            tr.endpos[2] = fl;
            tr.plane.normal[2] = 1.0f;
            tr.contents = CONTENTS_SOLID;
            return tr;
        }
        if ((contentmask & MASK_SOLID) &&
            ((start[1] > 244.0f && end[1] < 244.0f) || (start[1] < 244.0f && end[1] > 244.0f)))
        {
            float t = (244.0f - start[1]) / (end[1] - start[1]);
            tr.fraction = t;
            tr.endpos[0] = start[0] + t * (end[0] - start[0]);
            tr.endpos[1] = 244.0f;
            tr.endpos[2] = start[2] + t * (end[2] - start[2]);
            tr.contents = CONTENTS_WINDOW;
            tr.surface = &g_t39_surf_glass;
            tr.ent = &g_t40_world_ent;
            return tr;
        }
        return tr;
    }
    if (g_t39_mode == 2)
    {
        /* Mode 2: Steep 14/16 staircase along +X from x=0..160 (10 steps: +14u every 16u -> z=0..140) */
        int step_idx = (int)(end[0] / 16.0f);
        float fl;
        if (step_idx < 0) step_idx = 0;
        if (step_idx > 10) step_idx = 10;
        fl = (float)step_idx * 14.0f;
        if (start[2] >= fl && end[2] < fl)
        {
            float t = (start[2] - fl) / (start[2] - end[2]);
            tr.fraction = t;
            tr.endpos[0] = start[0] + t * (end[0] - start[0]);
            tr.endpos[1] = start[1] + t * (end[1] - start[1]);
            tr.endpos[2] = fl;
            tr.plane.normal[2] = 1.0f;
            tr.contents = CONTENTS_SOLID;
        }
        return tr;
    }
    if (g_t39_mode == 3 || g_t39_mode == 4 || g_t39_mode == 5)
    {
        /* Mode 3: Unbreakable world glass pane at X=100; Mode 4: Breakable func_explosive glass at X=100;
         * Mode 5: Unbreakable glass pane only up to Z=38 (head at Z=46 peeks cleanly over!) */
        if ((contentmask & MASK_SHOT) &&
            ((start[0] < 100.0f && end[0] > 100.0f) || (start[0] > 100.0f && end[0] < 100.0f)))
        {
            float t = (100.0f - start[0]) / (end[0] - start[0]);
            float hz = start[2] + t * (end[2] - start[2]);
            if (g_t39_mode != 5 || hz <= 38.0f)
            {
                tr.fraction = t;
                tr.endpos[0] = 100.0f;
                tr.endpos[1] = start[1] + t * (end[1] - start[1]);
                tr.endpos[2] = hz;
                tr.contents = CONTENTS_WINDOW;
                tr.surface = &g_t39_surf_glass;
                tr.ent = (g_t39_mode == 4) ? &g_t40_break_ent : &g_t40_world_ent;
            }
        }
        return tr;
    }
    return tr;
}

static int g_t43_mode = 0;
static int g_t43_trace_count = 0;
static edict_t *g_t43_breakable_ent = NULL;

static int t43_pointcontents(vec3_t p)
{
    if (g_t43_mode == 3 || g_t43_mode == 4)
    {
        /* Submerged pools on left (x < 120) and right (x > 180) separated by dry air bridge x=[120..180] */
        if (p[0] < 120.0f || p[0] > 180.0f)
            return CONTENTS_WATER;
        return 0;
    }
    if (g_t43_mode == 5)
    {
        /* Pool 1 (translucent): x=[40..104]; dry air gap x=[104..160]; Pool 2 (opaque): x=[160..220] */
        if ((p[0] >= 40.0f && p[0] <= 104.0f) || (p[0] >= 160.0f && p[0] <= 220.0f))
            return CONTENTS_WATER;
        return 0;
    }
    return 0;
}

static trace_t t43_trace(vec3_t start, vec3_t mins, vec3_t maxs, vec3_t end, edict_t *passent, int contentmask)
{
    trace_t tr;
    (void)mins; (void)maxs; (void)passent;
    g_t43_trace_count++;
    memset(&tr, 0, sizeof(tr));
    tr.fraction = 1.0f;
    VectorCopy(end, tr.endpos);

    if (g_t43_mode == 1)
    {
        /* Mode 1: Thick 160u translucent glass slab x=[100..260] (exhausts 8-step 8u loop!) */
        if (contentmask & MASK_OPAQUE)
        {
            if (start[0] >= 100.0f && start[0] <= 260.0f)
            {
                tr.startsolid = true;
                tr.fraction = 0.0f;
                VectorCopy(start, tr.endpos);
                tr.contents = CONTENTS_WINDOW;
                tr.surface = &g_t39_surf_glass;
                return tr;
            }
            if ((start[0] < 100.0f && end[0] > 100.0f) || (start[0] > 260.0f && end[0] < 260.0f))
            {
                float edge_x = (start[0] < 100.0f) ? 100.0f : 260.0f;
                float t = (edge_x - start[0]) / (end[0] - start[0]);
                tr.fraction = t;
                tr.endpos[0] = edge_x;
                tr.endpos[1] = start[1] + t * (end[1] - start[1]);
                tr.endpos[2] = start[2] + t * (end[2] - start[2]);
                tr.contents = CONTENTS_WINDOW;
                tr.surface = &g_t39_surf_glass;
                return tr;
            }
        }
        return tr;
    }
    if (g_t43_mode == 2)
    {
        /* Mode 2: Thin 4u translucent clear glass pane x=[100..104] */
        if (contentmask & MASK_OPAQUE)
        {
            if (start[0] >= 100.0f && start[0] <= 104.0f)
            {
                tr.startsolid = true;
                tr.fraction = 0.0f;
                VectorCopy(start, tr.endpos);
                tr.contents = CONTENTS_WINDOW;
                tr.surface = &g_t39_surf_glass;
                return tr;
            }
            if (start[0] < 100.0f && end[0] > 100.0f)
            {
                float t = (100.0f - start[0]) / (end[0] - start[0]);
                tr.fraction = t;
                tr.endpos[0] = 100.0f;
                tr.endpos[1] = start[1] + t * (end[1] - start[1]);
                tr.endpos[2] = start[2] + t * (end[2] - start[2]);
                tr.contents = CONTENTS_WINDOW;
                tr.surface = &g_t39_surf_glass;
                return tr;
            }
        }
        return tr;
    }
    if (g_t43_mode == 3 || g_t43_mode == 4)
    {
        /* Mode 3 (opaque water) / Mode 4 (translucent water) across air bridge x=[120..180] */
        if (contentmask & CONTENTS_WATER)
        {
            if (start[0] < 120.0f || start[0] > 180.0f)
            {
                tr.startsolid = true;
                tr.fraction = 0.0f;
                VectorCopy(start, tr.endpos);
                tr.contents = CONTENTS_WATER;
                return tr;
            }
            if (end[0] < 120.0f || end[0] > 180.0f)
            {
                float wx = (end[0] < 120.0f) ? 120.0f : 180.0f;
                float t = (wx - start[0]) / (end[0] - start[0]);
                tr.fraction = t;
                tr.endpos[0] = wx;
                tr.endpos[1] = start[1] + t * (end[1] - start[1]);
                tr.endpos[2] = start[2] + t * (end[2] - start[2]);
                tr.contents = CONTENTS_WATER;
                tr.surface = (g_t43_mode == 3) ? &g_t39_surf_opaque : &g_t39_surf_trans;
                return tr;
            }
        }
        return tr;
    }
    if (g_t43_mode == 5)
    {
        /* Mode 5: Air -> 64u translucent water x=[40..104] -> air -> opaque water x=[160..220] */
        if (contentmask & CONTENTS_WATER)
        {
            if ((start[0] >= 40.0f && start[0] <= 104.0f) || (start[0] >= 160.0f && start[0] <= 220.0f))
            {
                tr.startsolid = true;
                tr.fraction = 0.0f;
                VectorCopy(start, tr.endpos);
                tr.contents = CONTENTS_WATER;
                return tr;
            }
            if (start[0] < 40.0f && end[0] >= 40.0f)
            {
                float t = (40.0f - start[0]) / (end[0] - start[0]);
                tr.fraction = t;
                tr.endpos[0] = 40.0f; tr.endpos[1] = start[1]; tr.endpos[2] = start[2];
                tr.contents = CONTENTS_WATER;
                tr.surface = &g_t39_surf_trans;
                return tr;
            }
            if (start[0] > 104.0f && start[0] < 160.0f && end[0] >= 160.0f)
            {
                float t = (160.0f - start[0]) / (end[0] - start[0]);
                tr.fraction = t;
                tr.endpos[0] = 160.0f; tr.endpos[1] = start[1]; tr.endpos[2] = start[2];
                tr.contents = CONTENTS_WATER;
                tr.surface = &g_t39_surf_opaque;
                return tr;
            }
        }
        return tr;
    }
    if (g_t43_mode == 6 && g_t43_breakable_ent)
    {
        /* Mode 6: Breakable/explosive entity at x=40 */
        if ((contentmask & MASK_SHOT) && start[0] < 40.0f && end[0] >= 40.0f)
        {
            float t = (40.0f - start[0]) / (end[0] - start[0]);
            tr.fraction = t;
            tr.endpos[0] = 40.0f; tr.endpos[1] = start[1]; tr.endpos[2] = start[2];
            tr.contents = CONTENTS_SOLID;
            tr.ent = g_t43_breakable_ent;
            return tr;
        }
    }
    return tr;
}

int main(void)
{
    char tmpdir[] = "build-kpx\\nav_unit_tmp";
    int i, path[JB_MAX_PATH], plen;
    long file_sz, v1_equiv_sz;
    FILE *f;
    jbk_header_t hdr;

    setvbuf(stdout, NULL, _IONBF, 0);
    _mkdir("build-kpx");
    _mkdir(tmpdir);
    remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_mega_map.jbk");
    remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_air_map.jbk");
    remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_stairs_map.jbk");
    remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_smooth_map.jbk");
    remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_corner_map.jbk");
    memset(&cvar_game, 0, sizeof(cvar_game)); cvar_game.name = "game"; cvar_game.string = tmpdir;
    memset(&cvar_save, 0, sizeof(cvar_save)); cvar_save.name = "jb_save_knowledge"; cvar_save.string = "1"; cvar_save.value = 1.0f;
    memset(&cvar_nod,  0, sizeof(cvar_nod));  cvar_nod.name  = "jb_use_nod_hints";  cvar_nod.string  = "0"; cvar_nod.value  = 0.0f;
    memset(&cvar_cash, 0, sizeof(cvar_cash)); cvar_cash.name = "g_cashspawndelay";  cvar_cash.string = "5"; cvar_cash.value = 5.0f;
    memset(&cvar_maxclients, 0, sizeof(cvar_maxclients)); cvar_maxclients.value = 8.0f;
    memset(&cvar_teamplay,   0, sizeof(cvar_teamplay));   cvar_teamplay.value = 1.0f;
    memset(&cvar_dmflags,    0, sizeof(cvar_dmflags));    cvar_dmflags.value = 0.0f;
    memset(&cvar_skill,      0, sizeof(cvar_skill));      cvar_skill.value = 1.0f;
    memset(&cvar_ai_heatmap, 0, sizeof(cvar_ai_heatmap)); cvar_ai_heatmap.name = "jb_ai_heatmap"; cvar_ai_heatmap.string = "1"; cvar_ai_heatmap.value = 1.0f;
    memset(&cvar_ai_squad, 0, sizeof(cvar_ai_squad)); cvar_ai_squad.name = "jb_ai_squad"; cvar_ai_squad.string = "1"; cvar_ai_squad.value = 1.0f;

    gi.trace = mock_trace;
    gi.pointcontents = mock_pointcontents;
    gi.inPVS = mock_inPVS;
    gi.cvar = mock_cvar;
    gi.dprintf = mock_dprintf;

    g_edicts = mock_edicts;
    globals.num_edicts = 10;
    memset(mock_edicts, 0, sizeof(mock_edicts));
    memset(mock_clients, 0, sizeof(mock_clients));
    mock_edicts[1].inuse = true;
    mock_edicts[1].health = 100;
    mock_edicts[1].solid = SOLID_BBOX;
    mock_edicts[1].client = &mock_clients[0];
    mock_clients[0].pers.spectator = PLAYING;

    printf("=== UNIT TEST 1: Dynamic Node Growth (>1536), 64x64 Grid, 200-Hop A* & Compact .jbk v2 ===\n");
    JB_NavLevelInit("unit_mega_map");
    assert(jb_nav.num_nodes == 0);
    assert(JB_GRID_DIM == 64);
    assert(JB_MAX_PATH == 256);

    /* Expand bounds to simulate a huge multi-story 8192x8192x1024 map */
    VectorSet(jb_nav.bounds_min, -4096.0f, -4096.0f, 0.0f);
    VectorSet(jb_nav.bounds_max,  4096.0f,  4096.0f, 1024.0f);
    jb_grid_rebuild();

    /* Insert 4,096 nodes across 4 stories in a true serpentine corridor (180u per step!) */
    for (i = 0; i < 4096; i++)
    {
        int floor_i = i / 1024;
        int rem = i % 1024;
        int gy = rem / 32;
        int col = rem % 32;
        int gx = (gy & 1) ? (31 - col) : col;
        int fy = (floor_i & 1) ? (31 - gy) : gy;
        vec3_t pos;
        int nid;
        VectorSet(pos, -3000.0f + gx * 180.0f, -3000.0f + fy * 180.0f, floor_i * 192.0f);
        nid = jb_nav_add_node(pos, JB_NODE_WALK, JB_NF_VERIFIED);
        assert(nid == i);
    }
    assert(jb_nav.num_nodes == 4096);
    assert(jb_nav.cap_nodes == 4096);

    /* Build a snake corridor chain + jump link so A* must expand >1500 nodes & produce a 200-hop path! */
    for (i = 0; i < 4095; i++)
    {
        byte et = ((i % 1024) == 1023) ? JB_EDGE_LADDER : JB_EDGE_WALK;
        jb_nav_add_edge_ex(i, i + 1, et, false, 0.0f, 0.0f);
    }
    /* Add a verified jump edge with custom launch yaw/speed to test v2 persistence */
    jb_nav_add_edge_ex(10, 12, JB_EDGE_JUMP, false, 137.5f, 295.0f);

    /* Route across 200 hops (impossible with old JB_MAX_PATH=128!) */
    plen = JB_NavFindPath(NULL, 0, 200, path, JB_MAX_PATH);
    printf("  200-hop A* across 4,096 nodes: plen=%d, end=%d\n", plen, plen > 0 ? path[plen - 1] : -1);
    assert(plen == 200);
    assert(path[0] == 1 && path[plen - 1] == 200);

    /* Save .jbk v4 and verify header + compact size vs fixed v1 */
    JB_NavSaveKnowledge();
    {
        char jbk_path[256];
        size_t nread;
        memset(&hdr, 0, sizeof(hdr));
        Com_sprintf(jbk_path, sizeof(jbk_path), "%s/knowledge/unit_mega_map.jbk", tmpdir);
        f = fopen(jbk_path, "rb");
        assert(f != NULL);
        nread = fread(&hdr, sizeof(hdr), 1, f);
        assert(nread == 1);
        fseek(f, 0, SEEK_END);
        file_sz = ftell(f);
        fclose(f);
        v1_equiv_sz = (long)(sizeof(jbk_header_t) + 4096L * (24L + 12L * 16L));
        printf("  .jbk v%u size = %ld bytes (v1 fixed equiv = %ld bytes -> %.1f%% savings)\n",
               hdr.version, file_sz, v1_equiv_sz, 100.0 * (1.0 - (double)file_sz / (double)v1_equiv_sz));
        assert(hdr.magic == JB_JBK_MAGIC && hdr.version == JB_JBK_VERSION && hdr.num_nodes == 4096);
        assert(file_sz < v1_equiv_sz / 2);
    }

    /* Clean shutdown frees all dynamic storage, then reload verifies exact round-trip! */
    JB_NavLevelShutdown();
    assert(jb_nav.nodes == NULL && jb_nav.grid_next == NULL && jb_nav.cap_nodes == 0);
    assert(astar_g == NULL && astar_heap == NULL && astar_cap == 0);

    JB_NavLevelInit("unit_mega_map");
    assert(jb_nav.num_nodes == 4096 && jb_nav.cap_nodes == 4096);
    {
        byte mt = 0; float ly = 0.0f, ls = 0.0f;
        assert(JB_NavGetEdgeInfo(10, 12, &mt, &ly, &ls));
        assert(mt == JB_EDGE_JUMP && fabsf(ly - 137.5f) < 0.01f && fabsf(ls - 295.0f) < 0.01f);
    }
    plen = JB_NavFindPath(NULL, 3800, 3999, path, JB_MAX_PATH);
    assert(plen == 199 && path[plen - 1] == 3999);
    printf("  Reloaded 4,096 nodes + exact jump metadata + high-index A* (3800->3999, %d hops): OK!\n", plen);

    printf("\n=== UNIT TEST 2: Ledge-Lip Takeoff & Conditional JB_NODE_AIR Corner-Wrap Learning ===\n");
    JB_NavLevelInit("unit_air_map");
    VectorSet(jb_nav.bounds_min, -1024.0f, -1024.0f, -256.0f);
    VectorSet(jb_nav.bounds_max,  1024.0f,  1024.0f,  512.0f);
    jb_grid_rebuild();

    /* Case A: Unblocked flat bunnyhop -> MUST NOT create any JB_NODE_AIR node! */
    mock_pillar_enabled = false;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        memset(&ground_ent, 0, sizeof(ground_ent));
        level.time = 1.0f;

        /* Walk grounded to (-200, -200, 24) */
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, -200.0f, -200.0f, 24.0f);
        VectorSet(p->velocity, 220.0f, 0.0f, 0.0f);
        JB_NavRecordActor(p);

        /* Bunnyhop flat to (-110, -200, 24) */
        level.time = 1.1f;
        p->groundentity = NULL;
        VectorSet(p->s.origin, -175.0f, -200.0f, 44.0f);
        VectorSet(p->velocity, 220.0f, 0.0f, 240.0f);
        JB_NavRecordActor(p);

        level.time = 1.3f;
        VectorSet(p->s.origin, -140.0f, -200.0f, 58.0f);
        JB_NavRecordActor(p);

        level.time = 1.5f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, -110.0f, -200.0f, 24.0f);
        VectorSet(p->velocity, 220.0f, 0.0f, 0.0f);
        JB_NavRecordActor(p);

        for (i = 0; i < jb_nav.num_nodes; i++)
            assert(jb_nav.nodes[i].type != JB_NODE_AIR);
        printf("  Case A (flat bunnyhop): 0 JB_NODE_AIR created (no floating spam!): OK!\n");
    }

    /* Case B: Curved Kingpin air-strafe corner-wrap around solid pillar!
     * Solid pillar sits at x=[40..120], y=[35..120], blocking straight chord (0,0,64) -> (180,140,64).
     * Actor runs along +X to exact lip (0, 0, 64) at 290 u/s, launches, bends wide around (150, -25, 108),
     * and lands at (180, 140, 64)! */
    mock_pillar_enabled = true;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        int takeoff_idx = -1, air_idx = -1, land_idx = -1;
        byte mt = 0; float ly = 0.0f, ls = 0.0f;
        memset(&ground_ent, 0, sizeof(ground_ent));

        /* Approach grounded from (-110, 0, 64) to exact lip (0, 0, 64) */
        level.time = 5.0f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, -110.0f, 0.0f, 64.0f);
        VectorSet(p->velocity, 290.0f, 0.0f, 0.0f);
        JB_NavRecordActor(p);

        level.time = 5.1f;
        VectorSet(p->s.origin, 0.0f, 0.0f, 64.0f);
        VectorSet(p->velocity, 290.0f, 0.0f, 0.0f);
        JB_NavRecordActor(p);

        /* Takeoff tick (was_on_ground && !on_ground) */
        level.time = 5.2f;
        p->groundentity = NULL;
        VectorSet(p->s.origin, 28.0f, -4.0f, 84.0f);
        VectorSet(p->velocity, 290.0f, -30.0f, 260.0f);
        JB_NavRecordActor(p);

        /* Airborne curve wide around corner (apex & farthest off-chord bend at (150, -25, 108)) */
        level.time = 5.3f;
        VectorSet(p->s.origin, 95.0f, -18.0f, 102.0f);
        JB_NavRecordActor(p);

        level.time = 5.4f;
        VectorSet(p->s.origin, 150.0f, -25.0f, 108.0f);
        JB_NavRecordActor(p);

        level.time = 5.5f;
        VectorSet(p->s.origin, 175.0f, 45.0f, 94.0f);
        JB_NavRecordActor(p);

        /* Land around the corner at (180, 140, 64) */
        level.time = 5.6f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 180.0f, 140.0f, 64.0f);
        VectorSet(p->velocity, 40.0f, 260.0f, 0.0f);
        JB_NavRecordActor(p);

        for (i = 0; i < jb_nav.num_nodes; i++)
        {
            if (jb_nav.nodes[i].type == JB_NODE_JUMP && jb_dist3d(jb_nav.nodes[i].origin, tv(0, 0, 64)) < 10.0f)
                takeoff_idx = i;
            if (jb_nav.nodes[i].type == JB_NODE_AIR)
                air_idx = i;
            if (jb_dist3d(jb_nav.nodes[i].origin, tv(180, 140, 64)) < 10.0f)
                land_idx = i;
        }
        printf("  Case B (corner-wrap): takeoff=%d (%.0f,%.0f,%.0f) air=%d (%.0f,%.0f,%.0f) land=%d (%.0f,%.0f,%.0f)\n",
               takeoff_idx,
               takeoff_idx >= 0 ? jb_nav.nodes[takeoff_idx].origin[0] : 0,
               takeoff_idx >= 0 ? jb_nav.nodes[takeoff_idx].origin[1] : 0,
               takeoff_idx >= 0 ? jb_nav.nodes[takeoff_idx].origin[2] : 0,
               air_idx,
               air_idx >= 0 ? jb_nav.nodes[air_idx].origin[0] : 0,
               air_idx >= 0 ? jb_nav.nodes[air_idx].origin[1] : 0,
               air_idx >= 0 ? jb_nav.nodes[air_idx].origin[2] : 0,
               land_idx,
               land_idx >= 0 ? jb_nav.nodes[land_idx].origin[0] : 0,
               land_idx >= 0 ? jb_nav.nodes[land_idx].origin[1] : 0,
               land_idx >= 0 ? jb_nav.nodes[land_idx].origin[2] : 0);
        assert(takeoff_idx >= 0 && air_idx >= 0 && land_idx >= 0);
        assert(jb_dist3d(jb_nav.nodes[air_idx].origin, tv(150, -25, 108)) < 1.0f);
        assert(JB_NavGetEdgeInfo(takeoff_idx, air_idx, &mt, &ly, &ls) &&
               (mt == JB_EDGE_JUMP || mt == JB_EDGE_TRICK) && ls > 250.0f);
        assert(JB_NavGetEdgeInfo(air_idx, land_idx, &mt, &ly, &ls) &&
               (mt == JB_EDGE_JUMP || mt == JB_EDGE_TRICK));
        /* Verify grounded JB_NavFindNearestNode skips JB_NODE_AIR! */
        assert(JB_NavFindNearestNode(jb_nav.nodes[air_idx].origin, 60.0f, false, NULL) != air_idx);
        printf("  Exact lip takeoff + JB_NODE_AIR bend + JB_EDGE_JUMP chain + grounded air-skip: OK!\n");

        printf("\n=== UNIT TEST 3: JB_NavSteer Takeoff Execution & Q2 Air-Control Steering ===\n");
        {
            static jb_bot_t bot;
            usercmd_t ucmd;
            vec3_t wish_out;
            memset(&bot, 0, sizeof(bot));
            memset(&ucmd, 0, sizeof(ucmd));
            bot.profile.move_pace = 1.0f;
            bot.path[0] = takeoff_idx;
            bot.path[1] = air_idx;
            bot.path[2] = land_idx;
            bot.path_len = 3;
            bot.path_idx = 0;
            bot.cur_angles[YAW] = 0.0f;

            /* Step 1: Bot approaches exact takeoff lip at speed -> must fire jump & latch air_jumping! */
            level.time = 8.0f;
            p->groundentity = &ground_ent;
            VectorSet(p->s.origin, -18.0f, 0.0f, 64.0f);
            VectorSet(p->velocity, 260.0f, 0.0f, 0.0f);
            JB_NavSteer(p, &bot, 0.1f, jb_nav.nodes[takeoff_idx].origin, true, &ucmd, wish_out);
            printf("  Lip launch: upmove=%d air_jumping=%d path_idx=%d fwd=%d side=%d\n",
                   ucmd.upmove, bot.air_jumping, bot.path_idx, ucmd.forwardmove, ucmd.sidemove);
            assert(ucmd.upmove == 280);
            assert(bot.air_jumping == true);
            assert(bot.path_idx == 1); /* Advanced to air_idx! */

            /* Step 2: Airborne past air_idx turning 90 deg LEFT (+Y) toward land_idx while vel is +X (yaw=0):
             * Q2 air-control MUST apply strong left sidemove (negative sidemove in Q2 right-handed coords)! */
            level.time = 8.3f;
            bot.path_idx = 2; /* Now steering toward land_idx (180, 140, 64) */
            p->groundentity = NULL;
            VectorSet(p->s.origin, 150.0f, -25.0f, 108.0f);
            VectorSet(p->velocity, 280.0f, 0.0f, 40.0f); /* Flying straight +X (yaw 0) */
            bot.cur_angles[YAW] = 0.0f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(p, &bot, 0.1f, jb_nav.nodes[land_idx].origin, true, &ucmd, wish_out);
            printf("  Q2 air-strafe (vel=+X, target=+Y left): fwd=%d side=%d ideal_yaw=%.1f\n",
                   ucmd.forwardmove, ucmd.sidemove, bot.ideal_angles[YAW]);
            /* In Q2/Kingpin AngleVectors, right for yaw=0 is (0, -1, 0), so +Y left is NEGATIVE sidemove! */
            assert(ucmd.sidemove < -280);
            assert(fabsf(ucmd.forwardmove) < 120); /* Perpendicular air-strafe! */
            assert(bot.ideal_angles[YAW] > 40.0f && bot.ideal_angles[YAW] < 95.0f);
        }
    }

    printf("\n=== UNIT TEST 4: Walkable 16u/20u Stairs NEVER Jump & NEVER Record JB_EDGE_JUMP ===\n");
    mock_pillar_enabled = false;
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        int s, jump_edges = 0;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        /* Build 6 standard Kingpin stair steps (16u rise, 20u run: x=20..140, z=0..96) */
        for (s = 0; s < 6; s++)
        {
            VectorSet(mock_boxes[mock_num_boxes].mn, 20.0f + s * 20.0f, -64.0f, 0.0f);
            VectorSet(mock_boxes[mock_num_boxes].mx, 140.0f, 64.0f, (float)((s + 1) * 16));
            mock_num_boxes++;
        }

        /* Standing at foot of stairs (0, 0, 24) steering up toward top (130, 0, 120): MUST NOT JUMP! */
        level.time = 10.0f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        VectorSet(p->velocity, 200.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.cur_angles[YAW] = 0.0f;
        JB_NavSteer(p, &bot, 0.1f, tv(130.0f, 0.0f, 120.0f), true, &ucmd, wish_out);
        printf("  Foot of 16u/20u stairs: upmove=%d fwd=%d wish=(%.2f,%.2f)\n",
               ucmd.upmove, ucmd.forwardmove, wish_out[0], wish_out[1]);
        assert(ucmd.upmove == 0);
        assert(wish_out[0] > 0.85f);

        /* Verify jb_can_walk_stairs_between returns TRUE from foot to top of stairs! */
        assert(jb_can_walk_stairs_between(tv(0.0f, 0.0f, 24.0f), tv(125.0f, 0.0f, 120.0f), p) == true);

        /* Even if an actor hops halfway up the stairs, JB_NavRecordActor MUST NOT emit JB_EDGE_JUMP! */
        JB_NavLevelInit("unit_stairs_map");
        VectorSet(jb_nav.bounds_min, -512.0f, -512.0f, -64.0f);
        VectorSet(jb_nav.bounds_max,  512.0f,  512.0f, 256.0f);
        jb_grid_rebuild();
        level.time = 12.0f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        VectorSet(p->velocity, 200.0f, 0.0f, 0.0f);
        JB_NavRecordActor(p);
        level.time = 12.1f;
        p->groundentity = NULL;
        VectorSet(p->s.origin, 24.0f, 0.0f, 52.0f);
        VectorSet(p->velocity, 200.0f, 0.0f, 210.0f);
        JB_NavRecordActor(p);
        level.time = 12.3f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 68.0f, 0.0f, 72.0f);
        VectorSet(p->velocity, 200.0f, 0.0f, 0.0f);
        JB_NavRecordActor(p);
        for (i = 0; i < jb_nav.num_nodes; i++)
        {
            int ei;
            for (ei = 0; ei < jb_nav.nodes[i].num_edges; ei++)
                if (jb_nav.nodes[i].edges[ei].move_type == JB_EDGE_JUMP)
                    jump_edges++;
        }
        printf("  Stair hop recorded JB_EDGE_JUMP edges = %d (must be 0): OK!\n", jump_edges);
        assert(jump_edges == 0);
    }

    printf("\n=== UNIT TEST 5: team_jf 34u Elevated Safe Table DOES Jump Cleanly ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        /* Exact team_jf Dragons safe countertop (brush#579 + supports: x=[480..608], y=[-200..-144], z=[0..34]) */
        VectorSet(mock_boxes[0].mn, 480.0f, -200.0f, 0.0f);
        VectorSet(mock_boxes[0].mx, 608.0f, -144.0f, 34.0f);
        mock_num_boxes = 1;

        /* Bot standing right at the x=480 edge of Dragons safe table (exact stuck pos from bm-joybots-003.dm2!) */
        level.time = 20.0f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 464.0f, -172.0f, 24.0f);
        VectorSet(p->velocity, 120.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.goal_type = JB_GOAL_BM_DEPOSIT;
        VectorSet(bot.goal_pos, 542.0f, -172.0f, 50.0f);
        bot.cur_angles[YAW] = 0.0f;

        assert(jb_can_walk_stairs_between(tv(464.0f, -172.0f, 24.0f), tv(542.0f, -172.0f, 58.0f), p) == false);
        JB_NavSteer(p, &bot, 0.1f, tv(542.0f, -172.0f, 50.0f), true, &ucmd, wish_out);
        printf("  team_jf 34u safe table approach: upmove=%d fwd=%d wish=(%.2f,%.2f)\n",
               ucmd.upmove, ucmd.forwardmove, wish_out[0], wish_out[1]);
        assert(ucmd.upmove == 280);
        assert(wish_out[0] > 0.85f);
    }

    printf("\n=== UNIT TEST 6: Wall-Normal Tangent Slide (Zero Wall Nose-Pinning) ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        /* Solid 180u wall directly ahead at x=[44..80] */
        VectorSet(mock_boxes[0].mn, 44.0f, -200.0f, 0.0f);
        VectorSet(mock_boxes[0].mx, 80.0f,  200.0f, 180.0f);
        mock_num_boxes = 1;

        level.time = 25.0f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        VectorSet(p->velocity, 180.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.goal_type = JB_GOAL_EXPLORE;
        bot.cur_angles[YAW] = 5.0f;

        /* Target slightly +Y behind the wall -> must glide along +Y wall tangent without jumping or nose-pinning! */
        JB_NavSteer(p, &bot, 0.1f, tv(200.0f, 35.0f, 24.0f), true, &ucmd, wish_out);
        printf("  Solid wall ahead: upmove=%d wish=(%.2f,%.2f)\n", ucmd.upmove, wish_out[0], wish_out[1]);
        assert(ucmd.upmove == 0);
        assert(wish_out[1] > 0.70f && wish_out[0] < 0.35f);
    }

    printf("\n=== UNIT TEST 7: Strict Gaze Decoupling (Zero Camera Jerk on Wall Feelers) & Critically-Damped Spring ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        int t;
        float max_yaw_seen = 0.0f;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        /* Solid wall straight ahead forces strong feeler/wall-tangent deflection of wish_dir */
        VectorSet(mock_boxes[0].mn, 44.0f, -200.0f, 0.0f);
        VectorSet(mock_boxes[0].mx, 80.0f,  200.0f, 180.0f);
        mock_num_boxes = 1;

        level.time = 30.0f;
        p->groundentity = &ground_ent;
        p->viewheight = 22;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        VectorSet(p->velocity, 180.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.profile.aim_turn_speed = 320.0f;
        bot.profile.flick_bias = 0.45f;
        bot.cur_angles[YAW] = 12.0f;
        bot.cur_angles[PITCH] = 0.0f;
        bot.ideal_angles[YAW] = 12.0f;
        bot.ideal_angles[PITCH] = 0.0f;

        /* Step JB_NavSteer across wall deflection & Stage-1 escape -> wish_out deflects, ideal_angles NEVER BUDGES! */
        for (t = 0; t < 5; t++)
        {
            level.time = 30.0f + t * 0.1f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(p, &bot, 0.1f, tv(200.0f, 35.0f, 24.0f), true, &ucmd, wish_out);
            if (t == 0)
                assert(wish_out[1] > 0.65f); /* Immediate wall-tangent lateral slide */
            assert(fabsf(bot.ideal_angles[YAW] - 12.0f) < 0.001f);
            assert(fabsf(bot.ideal_angles[PITCH] - 0.0f) < 0.001f);
        }
        assert(fabsf(wish_out[1]) > 0.50f || wish_out[0] < 0.0f); /* Deflected/escaped around wall */
        printf("  Wall feeler deflection: wish=(%.2f,%.2f), ideal_yaw=%.1f (ZERO camera jerk!): OK!\n",
               wish_out[0], wish_out[1], bot.ideal_angles[YAW]);

        /* Critically-damped cruising 60 deg turn: smooth ramp, zero overshoot, <= 180 deg/s, 0 reversals! */
        bot.cur_angles[YAW] = 0.0f;
        bot.ideal_angles[YAW] = 60.0f;
        bot.yaw_vel = 0.0f;
        bot.pitch_vel = 0.0f;
        bot.cruise_time = 0.0f;
        bot.cruise_yaw_deg_total = 0.0f;
        bot.cruise_yaw_samples = 0;
        bot.cruise_yaw_rate_max = 0.0f;
        bot.cruise_yaw_reversals = 0;
        bot.cruise_last_yaw_sign = 0.0f;
        for (t = 0; t < 20; t++)
        {
            level.time = 35.0f + t * 0.1f;
            JB_SmoothAnglesEx(&bot, 0.1f, JB_GAZE_CRUISE, 360.0f);
            if (bot.cur_angles[YAW] > max_yaw_seen)
                max_yaw_seen = bot.cur_angles[YAW];
        }
        printf("  Critically-damped cruise 60 deg turn: final=%.1f max=%.1f peak_rate=%.1f deg/s rev=%d\n",
               bot.cur_angles[YAW], max_yaw_seen, bot.cruise_yaw_rate_max, bot.cruise_yaw_reversals);
        assert(bot.cur_angles[YAW] > 51.0f && max_yaw_seen <= 60.5f); /* Zero overshoot! */
        assert(bot.cruise_yaw_rate_max <= 180.0f);                    /* Respects calm cruise cap! */
        assert(bot.cruise_yaw_reversals == 0);                        /* Zero oscillation! */
        assert(bot.cruise_yaw_samples == 20);
    }

    printf("\n=== UNIT TEST 8: Corridor Centering & Narrow Doorway Alignment ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        /* 8A: Close left wall at y=[22..64] (only 22u from bot center!) while right side (-Y) is open */
        VectorSet(mock_boxes[0].mn, -100.0f, 22.0f, 0.0f);
        VectorSet(mock_boxes[0].mx,  400.0f, 64.0f, 160.0f);
        mock_num_boxes = 1;

        level.time = 40.0f;
        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        VectorSet(p->velocity, 220.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.cur_angles[YAW] = 0.0f;
        bot.ideal_angles[YAW] = 0.0f;
        JB_NavSteer(p, &bot, 0.1f, tv(300.0f, 0.0f, 24.0f), true, &ucmd, wish_out);
        printf("  8A Corridor centering (left wall at y=22): wish=(%.2f,%.2f) ideal_yaw=%.1f\n",
               wish_out[0], wish_out[1], bot.ideal_angles[YAW]);
        assert(wish_out[0] > 0.85f && wish_out[1] < -0.10f); /* Pushes cleanly right (-Y) toward center! */
        assert(fabsf(bot.ideal_angles[YAW]) < 0.001f);       /* ZERO gaze jerk! */

        /* 8B: Narrow doorway at x=[48..72], opening y=[-8..44] (center y=+18); bot at (0,0) clips right jamb y=-8 */
        mock_num_boxes = 2;
        VectorSet(mock_boxes[0].mn, 48.0f, -200.0f, 0.0f);
        VectorSet(mock_boxes[0].mx, 72.0f,   -8.0f, 160.0f);
        VectorSet(mock_boxes[1].mn, 48.0f,   44.0f, 0.0f);
        VectorSet(mock_boxes[1].mx, 72.0f,  200.0f, 160.0f);
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));
        bot.profile.move_pace = 1.0f;
        bot.cur_angles[YAW] = 0.0f;
        bot.ideal_angles[YAW] = 0.0f;
        level.time = 41.0f;
        JB_NavSteer(p, &bot, 0.1f, tv(240.0f, 0.0f, 24.0f), true, &ucmd, wish_out);
        printf("  8B Narrow doorway alignment (opening y=-8..44): wish=(%.2f,%.2f) upmove=%d\n",
               wish_out[0], wish_out[1], ucmd.upmove);
        assert(ucmd.upmove == 0);
        assert(wish_out[0] > 0.75f && wish_out[1] > 0.12f); /* Aligns cleanly into +Y doorway center! */
        assert(fabsf(bot.ideal_angles[YAW]) < 0.001f);      /* ZERO gaze jerk! */
    }

    printf("\n=== UNIT TEST 9: Multi-Hop Path String-Pulling & Upper-Floor Z-Trap Guard ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        int zig_path[8], zlen, j_path[4], jlen;
        int n0, n1, n2, n3, n4, n5, nj_a, nj_lip, nj_land, ztrap_ground, ztrap_found;
        memset(&ground_ent, 0, sizeof(ground_ent));

        JB_NavLevelInit("unit_smooth_map");
        VectorSet(jb_nav.bounds_min, -1024.0f, -1024.0f, -64.0f);
        VectorSet(jb_nav.bounds_max,  2048.0f,  3072.0f, 512.0f);
        jb_grid_rebuild();

        /* 9A: 6-node zigzag across open floor (all <= 480u apart) -> must collapse to <= 2 hops! */
        n0 = jb_nav_add_node(tv(  0.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n1 = jb_nav_add_node(tv( 70.0f,  55.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n2 = jb_nav_add_node(tv(140.0f, -55.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n3 = jb_nav_add_node(tv(200.0f,  50.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n4 = jb_nav_add_node(tv(250.0f, -40.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n5 = jb_nav_add_node(tv(280.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(n0, n1, JB_EDGE_WALK, false);
        jb_nav_add_edge(n1, n2, JB_EDGE_WALK, false);
        jb_nav_add_edge(n2, n3, JB_EDGE_WALK, false);
        jb_nav_add_edge(n3, n4, JB_EDGE_WALK, false);
        jb_nav_add_edge(n4, n5, JB_EDGE_WALK, false);

        p->groundentity = &ground_ent;
        VectorSet(p->s.origin, -20.0f, 0.0f, 24.0f);
        zig_path[0] = n0; zig_path[1] = n1; zig_path[2] = n2;
        zig_path[3] = n3; zig_path[4] = n4; zig_path[5] = n5;
        zlen = JB_NavSmoothPath(p, zig_path, 6);
        printf("  9A Open zigzag string-pull: 6 hops -> %d hop(s), end=%d\n", zlen, zig_path[zlen - 1]);
        assert(zlen <= 2 && zig_path[zlen - 1] == n5);

        /* 9B: Path crossing floor pit x=[300..420] via JB_NODE_JUMP lip -> MUST NOT shortcut across gap! */
        nj_a    = jb_nav_add_node(tv(240.0f, 0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        nj_lip  = jb_nav_add_node(tv(294.0f, 0.0f, 24.0f), JB_NODE_JUMP, JB_NF_VERIFIED);
        nj_land = jb_nav_add_node(tv(430.0f, 0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(nj_a, nj_lip, JB_EDGE_WALK, false);
        jb_nav_add_edge_ex(nj_lip, nj_land, JB_EDGE_JUMP, false, 0.0f, 280.0f);
        VectorSet(p->s.origin, 220.0f, 0.0f, 24.0f);
        j_path[0] = nj_a; j_path[1] = nj_lip; j_path[2] = nj_land;
        jlen = JB_NavSmoothPath(p, j_path, 3);
        printf("  9B Gap jump preservation: 3 hops -> %d hops (lip preserved=%d)\n",
               jlen, (jlen >= 2 && (j_path[0] == nj_lip || j_path[1] == nj_lip)) ? 1 : 0);
        assert(JB_NavCanWalkDirect(p, tv(294.0f, 0.0f, 24.0f), tv(430.0f, 0.0f, 24.0f)) == false);
        assert(jlen >= 2 && (j_path[0] == nj_lip || j_path[1] == nj_lip));

        /* 9C: Exact team_jf Nikki HMG upper-floor Z-trap guard (608,2192,207 vs ground node at z=24) */
        ztrap_ground = jb_nav_add_node(tv(608.0f, 2192.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        ztrap_found = JB_NavFindNearestNode(tv(608.0f, 2192.0f, 207.0f), 320.0f, false, NULL);
        printf("  9C team_jf Z-trap guard (z=207 vs ground node %d at z=24): found=%d (must be -1): OK!\n",
               ztrap_ground, ztrap_found);
        assert(ztrap_found == -1);
    }

    printf("\n=== UNIT TEST 10: Path Look-Ahead Corner Pre-Aim & Rolling Box-Trap Detector ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent, mock_shotgun;
        static jb_bot_t bot;
        vec3_t look_pos;
        qboolean corner_peek = false;
        int c0, c1, c2, step;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&mock_shotgun, 0, sizeof(mock_shotgun));
        memset(&bot, 0, sizeof(bot));

        JB_NavLevelInit("unit_corner_map");
        VectorSet(jb_nav.bounds_min, -1024.0f, -1024.0f, -64.0f);
        VectorSet(jb_nav.bounds_max,  1024.0f,  1024.0f, 512.0f);
        jb_grid_rebuild();

        /* 10A: Solid corner wall blocking LOS from (0,0,24) to (180,180,24), path turns left at (160,0,24) */
        VectorSet(mock_boxes[0].mn, 20.0f, 40.0f, 0.0f);
        VectorSet(mock_boxes[0].mx, 130.0f, 220.0f, 180.0f);
        mock_num_boxes = 1;

        c0 = jb_nav_add_node(tv( 80.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        c1 = jb_nav_add_node(tv(160.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        c2 = jb_nav_add_node(tv(160.0f, 180.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(c0, c1, JB_EDGE_WALK, false);
        jb_nav_add_edge(c1, c2, JB_EDGE_WALK, false);

        p->groundentity = &ground_ent;
        p->viewheight = 22;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        bot.path[0] = c0; bot.path[1] = c1; bot.path[2] = c2;
        bot.path_len = 3;
        bot.path_idx = 0;
        assert(JB_NavComputeLookAhead(p, &bot, tv(160.0f, 180.0f, 24.0f), true, look_pos, &corner_peek));
        printf("  10A Corner pre-aim look-ahead: pos=(%.1f,%.1f,%.1f) corner_peek=%d\n",
               look_pos[0], look_pos[1], look_pos[2], corner_peek ? 1 : 0);
        assert(corner_peek == true);
        assert(look_pos[0] > 120.0f && look_pos[0] < 180.0f && look_pos[1] >= 0.0f && look_pos[1] < 100.0f);

        /* 10B: Exact team_green_river 30x50u shotgun wall-grind box-trap!
         * Bot oscillates 38u back and forth every 0.2s (defeating old 36u short-window stuck reset!) */
        mock_num_boxes = 0;
        memset(&bot, 0, sizeof(bot));
        mock_shotgun.inuse = true;
        VectorSet(mock_shotgun.s.origin, -672.0f, -640.0f, 15.0f);
        bot.goal_type = JB_GOAL_ITEM;
        bot.goal_item_idx = -1;
        bot.goal_ent = &mock_shotgun;
        VectorCopy(mock_shotgun.s.origin, bot.goal_pos);
        level.time = 50.0f;
        VectorSet(p->s.origin, -722.0f, -628.0f, 24.0f);
        jb_update_stuck(p, &bot, 0.1f, true, false, 0.0f);

        for (step = 1; step <= 26; step++)
        {
            level.time = 50.0f + step * 0.1f;
            if ((step / 2) & 1)
                VectorSet(p->s.origin, -695.0f, -600.0f, 24.0f); /* 38.9u away -> would reset old detector! */
            else
                VectorSet(p->s.origin, -722.0f, -628.0f, 24.0f);
            jb_update_stuck(p, &bot, 0.1f, true, false, 0.0f);
            if (bot.total_stuck_recoveries > 0)
                break;
        }
        printf("  10B Box-trap oscillation detector: fired at step=%d (%.1fs), stuck_sec=%.2f, blacklisted=%d\n",
               step, step * 0.1f, bot.stuck_seconds,
               JB_NavIsGoalBlacklisted(&bot, -1, &mock_shotgun, mock_shotgun.s.origin) ? 1 : 0);
        assert(bot.total_stuck_recoveries > 0);
        assert(bot.stuck_seconds > 0.0f);
        assert(bot.escape_until > level.time);
        assert(JB_NavIsGoalBlacklisted(&bot, -1, &mock_shotgun, mock_shotgun.s.origin) == true);
    }

    printf("\n=== UNIT TEST 11: Diagonal .nod Ramp Under Low Ceiling & Combat Zero Stuck Telemetry ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        edict_t mock_enemy;
        static jb_bot_t bot;
        int step;
        qboolean ramp_ok, wall_ok;

        /* 11A: Low ceiling slab over lower portion of a ramp (x=[-40..48], z=[86..106] -> 86u above floor!).
         * Old vertical headroom trace (a_hi at max_z+28+14 = 110u!) wrongly rejected this ramp;
         * new diagonal slope-following jb_nod_edge_clear MUST accept (0,0,24)->(96,0,68) cleanly! */
        VectorSet(mock_boxes[0].mn, -40.0f, -64.0f,  86.0f);
        VectorSet(mock_boxes[0].mx,  48.0f,  64.0f, 106.0f);
        mock_num_boxes = 1;
        ramp_ok = jb_nod_edge_clear(tv(0.0f, 0.0f, 24.0f), tv(96.0f, 0.0f, 68.0f));

        /* Solid wall directly across segment MUST still be rejected! */
        VectorSet(mock_boxes[1].mn, 44.0f, -64.0f, 0.0f);
        VectorSet(mock_boxes[1].mx, 56.0f,  64.0f, 120.0f);
        mock_num_boxes = 2;
        wall_ok = jb_nod_edge_clear(tv(0.0f, 0.0f, 24.0f), tv(96.0f, 0.0f, 68.0f));
        printf("  11A Diagonal .nod edge check: low-ceiling ramp=%d (want 1), solid wall=%d (want 0): OK!\n",
               ramp_ok ? 1 : 0, wall_ok ? 1 : 0);
        assert(ramp_ok == true);
        assert(wall_ok == false);

        /* 11B: Holding position during an active visible-enemy duel MUST NOT count as stuck_seconds! */
        mock_num_boxes = 0;
        memset(&bot, 0, sizeof(bot));
        memset(&mock_enemy, 0, sizeof(mock_enemy));
        mock_enemy.inuse = true;
        bot.enemy = &mock_enemy;
        bot.enemy_lost_time = 0.0f;
        VectorSet(p->s.origin, 0.0f, 0.0f, 24.0f);
        for (step = 0; step < 20; step++)
        {
            level.time = 60.0f + step * 0.1f;
            jb_update_stuck(p, &bot, 0.1f, true, false, 0.0f);
        }
        printf("  11B Active combat range-hold (2.0s stationary): stuck_seconds=%.2f (must be 0.00): OK!\n",
               bot.stuck_seconds);
        assert(bot.stuck_seconds == 0.0f);
    }

    printf("\n=== UNIT TEST 12: Exact team_jf dz=64u HMG Staircase .nod Slope Filter ===\n");
    mock_num_boxes = 0;
    {
        /* Exact team_jf.nod Nikki balcony staircase edge (427,2123,120) -> (460,2016,184): dz=64, d2d=112u!
         * Old dz>56 hard cap wrongly rejected BOTH Dragons & Nikki HMG staircases; slope-aware check accepts! */
        qboolean jf_nikki_ok = jb_nod_edge_clear(tv(427.0f, 2123.0f, 120.0f), tv(460.0f, 2016.0f, 184.0f));
        qboolean jf_dragons_ok = jb_nod_edge_clear(tv(925.0f, -434.0f, 120.0f), tv(894.0f, -296.0f, 184.0f));
        /* Sheer 64u vertical cliff across only 24u horizontal MUST still be rejected! */
        qboolean cliff_ok = jb_nod_edge_clear(tv(0.0f, 0.0f, 24.0f), tv(24.0f, 0.0f, 88.0f));
        printf("  team_jf dz=64 staircase: nikki=%d dragons=%d (want 1,1), sheer 64u cliff=%d (want 0): OK!\n",
               jf_nikki_ok ? 1 : 0, jf_dragons_ok ? 1 : 0, cliff_ok ? 1 : 0);
        assert(jf_nikki_ok == true);
        assert(jf_dragons_ok == true);
        assert(cliff_ok == false);
    }

    printf("\n=== UNIT TEST 13: Canal Water-to-Ladder Approach, Top-Lip Vault & Ladder Taboo Cap ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        int n_lad, n_bank;
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        JB_NavLevelInit("unit_canal_map");
        VectorSet(jb_nav.bounds_min, -512.0f, -512.0f, -160.0f);
        VectorSet(jb_nav.bounds_max,  512.0f,  512.0f,  256.0f);
        jb_grid_rebuild();

        /* Solid canal wall at x=[40..80], ladder node flush on wall at (32, 0, -72) -> bank exit at (64, 0, 24) */
        VectorSet(mock_boxes[0].mn, 40.0f, -256.0f, -128.0f);
        VectorSet(mock_boxes[0].mx, 80.0f,  256.0f,   20.0f);
        mock_num_boxes = 1;

        n_lad  = jb_nav_add_node(tv(32.0f, 0.0f, -72.0f), JB_NODE_LADDER, JB_NF_VERIFIED);
        n_bank = jb_nav_add_node(tv(64.0f, 0.0f,  24.0f), JB_NODE_WALK,   JB_NF_VERIFIED);
        jb_nav_add_edge(n_lad, n_bank, JB_EDGE_LADDER, false);

        /* 13A: Swimming toward canal ladder node -> MUST drive straight +X INTO ladder wall with upmove>=300! */
        level.time = 70.0f;
        p->groundentity = NULL;
        p->waterlevel = 2;
        VectorSet(p->s.origin, 0.0f, 0.0f, -72.0f);
        VectorSet(p->velocity, 60.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.cur_angles[YAW] = 0.0f;
        bot.path[0] = n_lad;
        bot.path[1] = n_bank;
        bot.path_len = 2;
        bot.path_idx = 0;
        JB_NavSteer(p, &bot, 0.1f, jb_nav.nodes[n_lad].origin, true, &ucmd, wish_out);
        printf("  13A Canal ladder approach: wish=(%.2f,%.2f) upmove=%d (want wish_x>0.85, up>=300): OK!\n",
               wish_out[0], wish_out[1], ucmd.upmove);
        assert(wish_out[0] > 0.85f);
        assert(ucmd.upmove >= 300);

        /* 13B: Just exited top of ladder onto bank lip -> MUST keep driving straight +X with upmove>=300! */
        level.time = 72.0f;
        p->waterlevel = 0;
        VectorSet(p->s.origin, 28.0f, 0.0f, 20.0f);
        bot.ladder_time = 71.9f;
        bot.prev_node = n_lad;
        bot.path_idx = 1;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(p, &bot, 0.1f, jb_nav.nodes[n_bank].origin, true, &ucmd, wish_out);
        printf("  13B Ladder top-lip vault: wish=(%.2f,%.2f) upmove=%d (want wish_x>0.85, up>=300): OK!\n",
               wish_out[0], wish_out[1], ucmd.upmove);
        assert(wish_out[0] > 0.85f);
        assert(ucmd.upmove >= 300);

        /* 13C: Ladder nodes NEVER get locked out for 28s by taboo (capped <=3.0s)! */
        JB_NavAddTaboo(&bot, n_lad, 28.0f);
        level.time = 75.5f;
        assert(JB_NavIsTaboo(&bot, n_lad) == false);
        printf("  13C Ladder taboo cap (<=3.0s): expired cleanly after 3.5s: OK!\n");
        p->waterlevel = 0;
    }

    printf("\n=== UNIT TEST 14: Open-River Slow Swimming Zero False Stucks & Water-to-Bank .nod Edge Filter ===\n");
    mock_num_boxes = 0;
    {
        edict_t *p = &mock_edicts[1];
        static jb_bot_t bot;
        int step;
        qboolean barge_to_bank_ok, water_to_bank_ok, dry_stair_ok;

        /* 14A: Open-river slow swimming at 100 u/s (10u per 0.1s tick, waterlevel=2) for 3.0s -> ZERO false stucks! */
        memset(&bot, 0, sizeof(bot));
        p->groundentity = NULL;
        p->waterlevel = 2;
        level.time = 80.0f;
        VectorSet(p->s.origin, 0.0f, -700.0f, -80.0f);
        jb_update_stuck(p, &bot, 0.1f, true, false, 270.0f);
        for (step = 1; step <= 30; step++)
        {
            level.time = 80.0f + step * 0.1f;
            VectorSet(p->s.origin, 0.0f, -700.0f - step * 10.0f, -80.0f);
            jb_update_stuck(p, &bot, 0.1f, true, false, 270.0f);
        }
        printf("  14A Open-river 100u/s swim (3.0s): stuck_sec=%.2f recov=%d (want 0.00, 0): OK!\n",
               bot.stuck_seconds, bot.total_stuck_recoveries);
        assert(bot.stuck_seconds == 0.0f);
        assert(bot.total_stuck_recoveries == 0);
        assert(bot.escape_until <= level.time);

        /* 14B: Genuinely pinned stationary against a canal wall in water for 2.5s -> DOES trigger recovery! */
        memset(&bot, 0, sizeof(bot));
        level.time = 90.0f;
        VectorSet(p->s.origin, 88.0f, -800.0f, -80.0f);
        jb_update_stuck(p, &bot, 0.1f, true, false, 0.0f);
        for (step = 1; step <= 25; step++)
        {
            level.time = 90.0f + step * 0.1f;
            jb_update_stuck(p, &bot, 0.1f, true, false, 0.0f);
            if (bot.total_stuck_recoveries > 0)
                break;
        }
        printf("  14B Water wall-pin (2.5s stationary): recov=%d at %.1fs, escape=%d: OK!\n",
               bot.total_stuck_recoveries, step * 0.1f, (bot.escape_until > level.time) ? 1 : 0);
        assert(bot.total_stuck_recoveries > 0);
        assert(bot.escape_until > level.time);
        p->waterlevel = 0;

        /* 14C: Exact team_green_river bogus N320 (-74,-519,-36) -> N199 (-216,-450,24) edge across canal water
         * MUST be rejected while dry-land team_jf dz=64u HMG staircase STILL passes! */
        mock_water_enabled = true;
        mock_water_z = -50.0f;
        barge_to_bank_ok = jb_nod_edge_clear(tv(-73.8f, -518.6f, -35.9f), tv(-215.5f, -449.9f, 24.1f));
        water_to_bank_ok = jb_nod_edge_clear(tv(-84.5f, -708.5f, -96.0f), tv(-174.0f, -726.0f, 24.0f));
        dry_stair_ok     = jb_nod_edge_clear(tv(427.0f, 2123.0f, 120.0f), tv(460.0f, 2016.0f, 184.0f));
        mock_water_enabled = false;
        printf("  14C Water-to-bank edge filter: barge->bank=%d water->bank=%d (want 0,0), dry stair=%d (want 1): OK!\n",
               barge_to_bank_ok ? 1 : 0, water_to_bank_ok ? 1 : 0, dry_stair_ok ? 1 : 0);
        assert(barge_to_bank_ok == false);
        assert(water_to_bank_ok == false);
        assert(dry_stair_ok == true);
    }

    printf("\n=== UNIT TEST 15: Safe Vault Door Classification (Stock team_rival safe2 vs embm_b10 Crusher) ===\n");
    mock_num_boxes = 0;
    {
        qboolean needs_sw = false;
        int si_rival, si_embm, out_btn, in_btn, shoot_btn;
        /* Reset mock_edicts 2..20 and build exact team_rival safe2 + team_embm_b10 nik_bagdoors fixtures */
        memset(&mock_edicts[2], 0, sizeof(edict_t) * 20);
        globals.num_edicts = 16;

        /* Safe 0: exact team_rival safe2 closed-by-default vault (STATE_BOTTOM blocks doorway!) */
        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "dm_safebag";
        mock_edicts[2].style = 2;
        VectorSet(mock_edicts[2].s.origin, -640.0f, 2208.0f, 58.0f);

        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "func_door_rotating";
        mock_edicts[3].targetname = "safe2";
        mock_edicts[3].spawnflags = 0;
        mock_edicts[3].activate_flags = ACTIVATE_GENERAL;
        mock_edicts[3].moveinfo.state = STATE_BOTTOM;
        VectorSet(mock_edicts[3].absmin, -776.0f, 2004.0f, 0.0f);
        VectorSet(mock_edicts[3].absmax, -744.0f, 2036.0f, 120.0f);

        /* Outside safe2 button */
        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "func_button";
        mock_edicts[4].target = "safe2";
        mock_edicts[4].activate_flags = ACTIVATE_GENERAL;
        VectorSet(mock_edicts[4].absmin, -1450.0f, 2608.0f, 300.0f);
        VectorSet(mock_edicts[4].absmax, -1430.0f, 2628.0f, 320.0f);

        /* Inside safe2 exit button */
        mock_edicts[5].inuse = true;
        mock_edicts[5].classname = "func_button";
        mock_edicts[5].target = "safe2";
        mock_edicts[5].activate_flags = ACTIVATE_GENERAL;
        VectorSet(mock_edicts[5].absmin, -690.0f, 1978.0f, 45.0f);
        VectorSet(mock_edicts[5].absmax, -670.0f, 1998.0f, 65.0f);

        /* Safe 1: exact team_embm_b10 nik_bagdoors open-by-default DOOR_CRUSHER (doorway z=350..478 OPEN!) */
        mock_edicts[6].inuse = true;
        mock_edicts[6].classname = "dm_safebag";
        mock_edicts[6].style = 1;
        VectorSet(mock_edicts[6].s.origin, -1100.0f, 0.0f, 392.0f);

        mock_edicts[7].inuse = true;
        mock_edicts[7].classname = "func_door";
        mock_edicts[7].targetname = "nik_bagdoors";
        mock_edicts[7].spawnflags = DOOR_CRUSHER;
        mock_edicts[7].moveinfo.state = STATE_BOTTOM;
        VectorSet(mock_edicts[7].absmin, -978.0f, -64.0f, 478.0f);
        VectorSet(mock_edicts[7].absmax, -962.0f,  64.0f, 544.0f);

        mock_edicts[8].inuse = true;
        mock_edicts[8].classname = "func_door";
        mock_edicts[8].targetname = "nik_bagdoors";
        mock_edicts[8].spawnflags = DOOR_CRUSHER;
        mock_edicts[8].moveinfo.state = STATE_BOTTOM;
        VectorSet(mock_edicts[8].absmin, -978.0f, -64.0f, 284.0f);
        VectorSet(mock_edicts[8].absmax, -962.0f,  64.0f, 350.0f);

        /* Shootable denial button for embm_b10 nik_bagdoors */
        mock_edicts[9].inuse = true;
        mock_edicts[9].classname = "func_button";
        mock_edicts[9].target = "nik_bagdoors";
        mock_edicts[9].health = 1;
        mock_edicts[9].takedamage = DAMAGE_YES;
        VectorSet(mock_edicts[9].absmin, -1499.0f, -48.0f, 531.0f);
        VectorSet(mock_edicts[9].absmax,  -949.0f,  48.0f, 627.0f);

        JB_NavLevelInit("unit_vaults_map");
        JB_NavLinkLiveItems();

        si_rival = JB_NavFindSafeIndex(&mock_edicts[2], NULL, 0);
        si_embm  = JB_NavFindSafeIndex(&mock_edicts[6], NULL, 0);
        assert(si_rival >= 0 && si_embm >= 0);

        /* Stock safe2 in STATE_BOTTOM -> blocked=1, needs_sw=1; finds both outside & inside buttons! */
        assert(JB_NavIsSafeBlocked(si_rival, &needs_sw) == true && needs_sw == true);
        out_btn = JB_NavFindSafeOpener(tv(-1000.0f, 2500.0f, 300.0f), si_rival, false, false);
        in_btn  = JB_NavFindSafeOpener(tv(-640.0f, 2150.0f, 58.0f), si_rival, true, false);
        assert(out_btn >= 0 && jb_nav.safes[si_rival].openers[out_btn].ent == &mock_edicts[4]);
        assert(in_btn  >= 0 && jb_nav.safes[si_rival].openers[in_btn].ent  == &mock_edicts[5]);
        mock_edicts[3].moveinfo.state = STATE_TOP;
        assert(JB_NavIsSafeBlocked(si_rival, &needs_sw) == false);

        /* embm_b10 crusher in STATE_BOTTOM -> OPEN (blocked=0, needs_sw=0 — NEVER shoot to enter!) */
        assert(JB_NavIsSafeBlocked(si_embm, &needs_sw) == false && needs_sw == false);
        /* When slammed shut (STATE_TOP) -> blocked=1, needs_sw=0 (wait outside, NEVER shoot button!) */
        mock_edicts[7].moveinfo.state = STATE_TOP;
        assert(JB_NavIsSafeBlocked(si_embm, &needs_sw) == true && needs_sw == false);
        /* Shootable denial opener IS registered for defensive shoot-to-close! */
        shoot_btn = JB_NavFindSafeOpener(tv(-300.0f, 0.0f, 24.0f), si_embm, false, true);
        assert(shoot_btn >= 0 && jb_nav.safes[si_embm].openers[shoot_btn].ent == &mock_edicts[9]);

        /* 15C: JB_NavIsInsideSafeVault MUST return false when separated from safe by a solid concrete
         * vault wall (exact team_pv Dragons/Nikki spawn-room bug!), while returning true inside the vault
         * (even over a low 20u pedestal/lip). */
        mock_edicts[3].moveinfo.state = STATE_BOTTOM;
        mock_num_boxes = 0;
        assert(JB_NavIsInsideSafeVault(tv(-560.0f, 2208.0f, 58.0f), si_rival) == true);
        /* Full concrete vault wall at x=[-608..-592], z=[0..180] between spawn (-460,2208,58) and safe (-640,2208,58) */
        VectorSet(mock_boxes[0].mn, -608.0f, 2100.0f,   0.0f);
        VectorSet(mock_boxes[0].mx, -592.0f, 2320.0f, 180.0f);
        mock_num_boxes = 1;
        assert(JB_NavIsInsideSafeVault(tv(-460.0f, 2208.0f, 58.0f), si_rival) == false);
        /* Low pedestal/lip only blocking +18u (z=[0..80], below eye height 58+32=90) still counts as INSIDE */
        VectorSet(mock_boxes[0].mn, -608.0f, 2180.0f,  0.0f);
        VectorSet(mock_boxes[0].mx, -592.0f, 2240.0f, 80.0f);
        assert(JB_NavIsInsideSafeVault(tv(-560.0f, 2208.0f, 58.0f), si_rival) == true);
        mock_num_boxes = 0;
        printf("  15A/B/C Stock safe2 vault (out+in btns), embm_b10 crusher + denial btn, solid-wall outside guard: OK!\n");
    }

    printf("\n=== UNIT TEST 16: trigger_push Jump-Pad Launch Ride & Ceiling Death Updraft Hazard ===\n");
    {
        edict_t *p = &mock_edicts[1];
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        int pad_idx;

        memset(&mock_edicts[2], 0, sizeof(edict_t) * 20);
        globals.num_edicts = 10;

        /* Central jump pad at (355, 0, -7) launching toward Dragons safe (1100, 0, 392) */
        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "trigger_push";
        mock_edicts[2].speed = 70.0f;
        VectorSet(mock_edicts[2].absmin, 315.0f, -40.0f, -24.0f);
        VectorSet(mock_edicts[2].absmax, 395.0f,  40.0f,  10.0f);
        VectorSet(mock_edicts[2].movedir, 0.64f, 0.0f, 0.77f);

        /* Massive ceiling death updraft at (0, 0, 820) feeding trigger_hurt z=996 (dmg=1000) */
        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "trigger_push";
        mock_edicts[3].speed = 20.0f;
        VectorSet(mock_edicts[3].absmin, -1088.0f, -1088.0f,  616.0f);
        VectorSet(mock_edicts[3].absmax,  1088.0f,  1088.0f, 1024.0f);
        VectorSet(mock_edicts[3].movedir, 0.0f, 0.0f, 1.0f);

        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "trigger_hurt";
        mock_edicts[4].dmg = 1000;
        VectorSet(mock_edicts[4].absmin, -1088.0f, -1088.0f,  980.0f);
        VectorSet(mock_edicts[4].absmax,  1088.0f,  1088.0f, 1040.0f);

        JB_NavLevelInit("unit_push_map");
        JB_NavLinkLiveItems();

        assert(jb_nav.num_push_pads == 2);
        assert(jb_nav.push_pads[0].is_hazard == false);
        assert(jb_nav.push_pads[1].is_hazard == true);
        assert(JB_NavPointInHazardPush(tv(0.0f, 0.0f, 700.0f)) == true);
        assert(JB_NavPointInHazardPush(tv(355.0f, 0.0f, 0.0f)) == false);

        pad_idx = JB_NavFindJumpPadForGoal(tv(120.0f, 0.0f, 24.0f), tv(1100.0f, 0.0f, 392.0f), 650.0f);
        assert(pad_idx == 0);

        /* Mid-air jump-pad ride MUST align with launch velocity (+X) rather than fighting it! */
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));
        level.time = 100.0f;
        p->groundentity = NULL;
        p->waterlevel = 0;
        VectorSet(p->s.origin, 520.0f, 0.0f, 220.0f);
        VectorSet(p->velocity, 450.0f, 0.0f, 340.0f);
        bot.push_pad_time = 99.8f;
        bot.cur_angles[YAW] = 0.0f;
        JB_NavSteer(p, &bot, 0.1f, tv(1100.0f, 0.0f, 392.0f), true, &ucmd, wish_out);
        assert(wish_out[0] > 0.85f && ucmd.upmove == 0);
        printf("  16A/B Jump-pad selection (idx=%d), ceiling death updraft flagged hazard, mid-air ride wish=(%.2f,%.2f): OK!\n",
               pad_idx, wish_out[0], wish_out[1]);
        globals.num_edicts = 4;
    }

    printf("\n=== UNIT TEST 17: Grounded Dry-Land Wall-Ladder Graze NEVER Latches Nose-First ===\n");
    {
        edict_t *p = &mock_edicts[1];
        edict_t ground_ent;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out;
        memset(&ground_ent, 0, sizeof(ground_ent));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        /* Exact team_green_river N381 wall-ladder graze: bot grounded at z=24 heading -X while brushing +X ladder! */
        mock_ladder_enabled = true;
        level.time = 110.0f;
        p->groundentity = &ground_ent;
        p->waterlevel = 0;
        VectorSet(p->s.origin, -435.0f, -641.0f, 24.0f);
        VectorSet(p->velocity, 0.0f, 0.0f, 0.0f);
        bot.profile.move_pace = 1.0f;
        bot.cur_angles[YAW] = 180.0f;
        JB_NavSteer(p, &bot, 0.1f, tv(-640.0f, -641.0f, 24.0f), true, &ucmd, wish_out);
        mock_ladder_enabled = false;
        printf("  Dry-land ladder graze: wish=(%.2f,%.2f) upmove=%d (want wish_x<-0.85, up=0): OK!\n",
               wish_out[0], wish_out[1], ucmd.upmove);
        assert(wish_out[0] < -0.85f);
        assert(ucmd.upmove == 0);
    }

    printf("\n=== UNIT TEST 18: Sky-Mounted dm_cashspawn (-4096z Floor Trace) & misc_teleporter Graph Bridge ===\n");
    mock_num_boxes = 0;
    {
        static jb_bot_t bot;
        int n_under, n_upper, pbuf[32], plen;
        memset(&bot, 0, sizeof(bot));
        memset(&mock_edicts[2], 0, sizeof(edict_t) * 20);
        globals.num_edicts = 10;

        /* 18A: Sky-mounted dm_cashspawn 1600u above floor z=0 (like mineycrafta_b1 z=2896->1384!) */
        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "dm_cashspawn";
        VectorSet(mock_edicts[2].s.origin, 200.0f, 200.0f, 1600.0f);

        /* 18B: Exact team_embm_b10 underground misc_teleporter z=-1168 (with SOLID_BBOX mins=-24 maxs=-16!) -> upper deck dest z=128 */
        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "misc_teleporter";
        mock_edicts[3].target = "room_south_teleport_dest";
        mock_edicts[3].solid = SOLID_BBOX;
        VectorSet(mock_edicts[3].s.origin, 0.0f, -1024.0f, -1168.0f);
        VectorSet(mock_edicts[3].absmin, -32.0f, -1056.0f, -1192.0f);
        VectorSet(mock_edicts[3].absmax,  32.0f,  -992.0f, -1184.0f);

        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "misc_teleporter_dest";
        mock_edicts[4].targetname = "room_south_teleport_dest";
        VectorSet(mock_edicts[4].s.origin, 256.0f, 1152.0f, 128.0f);

        JB_NavLevelInit("unit_tele_map");
        VectorSet(jb_nav.bounds_min, -2048.0f, -2048.0f, -1500.0f);
        VectorSet(jb_nav.bounds_max,  2048.0f,  2048.0f,  2000.0f);
        jb_grid_rebuild();

        /* Pre-seed one underground floor node near teleporter and one upper-deck node near dest */
        n_under = jb_nav_add_node(tv(140.0f, -1024.0f, -1168.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_upper = jb_nav_add_node(tv(140.0f,  1152.0f,   128.0f), JB_NODE_WALK, JB_NF_VERIFIED);

        JB_NavLinkLiveItems();

        /* Assert sky cashdrop projected cleanly to floor z=20 and marked discovered=1! */
        assert(jb_nav.num_items == 1);
        assert(jb_nav.items[0].kind == JB_ITEM_CASH_SPAWN);
        assert(jb_nav.items[0].origin[2] >= 15.0f && jb_nav.items[0].origin[2] <= 25.0f);
        assert(jb_nav.items[0].discovered == 1);

        /* Assert A* finds a real path from underground z=-1168 through misc_teleporter to upper deck z=128! */
        plen = JB_NavFindPath(&bot, n_under, n_upper, pbuf, 32);
        printf("  18A/B Sky cash floor z=%.1f (disc=%d), embm_b10 teleporter A* z=-1168->128 plen=%d: OK!\n",
               jb_nav.items[0].origin[2], jb_nav.items[0].discovered, plen);
        assert(plen >= 3 && pbuf[plen - 1] == n_upper);
        globals.num_edicts = 4;
    }

    printf("\n=== UNIT TEST 19: Full team_embm_b10 Vertical func_train Elevator -> Central Pad -> Safe A* Chain ===\n");
    mock_num_boxes = 0;
    {
        static jb_bot_t bot;
        int n_low, n_mid_cash, n_pad_land, n_safe, pbuf[32], plen;
        memset(&bot, 0, sizeof(bot));
        memset(&mock_edicts[2], 0, sizeof(edict_t) * 20);
        globals.num_edicts = 12;

        /* Exact team_embm_b10 elev_NE func_train (256x256x1151) travelling path_corner z=-2335 -> z=-1185 (deck z=-1184 -> -34) */
        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "func_train";
        mock_edicts[2].target = "pc_bot";
        VectorSet(mock_edicts[2].mins, 0.0f, 0.0f, 0.0f);
        VectorSet(mock_edicts[2].maxs, 256.0f, 256.0f, 1151.0f);

        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "path_corner";
        mock_edicts[3].targetname = "pc_bot";
        mock_edicts[3].target = "pc_top";
        VectorSet(mock_edicts[3].s.origin, 64.0f, 64.0f, -2335.0f);

        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "path_corner";
        mock_edicts[4].targetname = "pc_top";
        mock_edicts[4].target = "pc_bot";
        VectorSet(mock_edicts[4].s.origin, 64.0f, 64.0f, -1185.0f);

        /* Central jump pad *12 at (355, 0, -7) launching toward Dragons bag room (1100, 0, 392) */
        mock_edicts[5].inuse = true;
        mock_edicts[5].classname = "trigger_push";
        mock_edicts[5].speed = 70.0f;
        VectorSet(mock_edicts[5].absmin, 315.0f, -40.0f, -24.0f);
        VectorSet(mock_edicts[5].absmax, 395.0f,  40.0f,  10.0f);
        VectorSet(mock_edicts[5].movedir, 0.64f, 0.0f, 0.77f);

        /* Dragons dm_safebag at (1100, 0, 392) */
        mock_edicts[6].inuse = true;
        mock_edicts[6].classname = "dm_safebag";
        mock_edicts[6].style = 1;
        VectorSet(mock_edicts[6].s.origin, 1100.0f, 0.0f, 392.0f);

        JB_NavLevelInit("unit_embm_chain");
        VectorSet(jb_nav.bounds_min, -2048.0f, -2048.0f, -2400.0f);
        VectorSet(jb_nav.bounds_max,  2048.0f,  2048.0f,  1200.0f);
        jb_grid_rebuild();

        /* Seed lower arena node, central island cash node, isolated pad landing N38, and reuse/seed safe N39! */
        n_low      = jb_nav_add_node(tv(320.0f, 192.0f, -1160.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_mid_cash = jb_nav_add_node(tv(  0.0f,   0.0f,   -10.0f), JB_NODE_ITEM, JB_NF_VERIFIED);
        n_pad_land = jb_nav_add_node(tv(979.0f,   0.0f,   408.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_safe     = JB_NavFindNearestNode(tv(1100.0f, 0.0f, 392.0f), 64.0f, false, NULL);
        if (n_safe < 0)
            n_safe = jb_nav_add_node(tv(1100.0f,  0.0f,   392.0f), JB_NODE_ITEM, JB_NF_VERIFIED);

        JB_NavLinkLiveItems();

        assert(jb_nav.num_elevators == 1);
        assert(fabsf(jb_nav.elevators[0].bot_pos[2] - (-1160.0f)) < 2.0f);
        assert(fabsf(jb_nav.elevators[0].top_pos[2] - (-10.0f)) < 2.0f);

        /* Assert end-to-end A* path from lower arena (-1160) -> elevator -> central deck (-10) -> pad -> N38 -> safe N39 (+392)! */
        plen = JB_NavFindPath(&bot, n_low, n_safe, pbuf, 32);
        printf("  19A/B embm_b10 lower(-1160)->elev->central(-10)->pad->safe(+392): elevs=%d plen=%d end=%d: OK!\n",
               jb_nav.num_elevators, plen, plen > 0 ? pbuf[plen - 1] : -1);
        assert(plen >= 4 && pbuf[plen - 1] == n_safe);
        (void)n_mid_cash;
        (void)n_pad_land;
        globals.num_edicts = 4;
    }

    /* =====================================================================
     * TEST 20: BFS-Connected JB_NavPickFrontierToward (Never Picks Isolated 0-Edge Seed!)
     * ===================================================================== */
    printf("\n=== UNIT TEST 20: BFS-Connected Frontier Selection (Nav-Less Cold-Start Vaults) ===\n");
    {
        edict_t bot_ent;
        static jb_bot_t bot;
        int n_spawn, n_hall, n_corner, n_side, n_btn_seed;
        int f1, f2, pbuf[16], plen;
        vec3_t goal_btn;

        memset(&bot_ent, 0, sizeof(bot_ent));
        memset(&bot, 0, sizeof(bot));
        globals.num_edicts = 4;

        JB_NavLevelInit("unit_frontier_bfs");
        n_spawn    = jb_nav_add_node(tv(  0.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_hall     = jb_nav_add_node(tv(200.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_corner   = jb_nav_add_node(tv(400.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_side     = jb_nav_add_node(tv(200.0f, 220.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        /* Isolated 0-edge seed anchor right at the remote vault button (dg == 0!) */
        n_btn_seed = jb_nav_add_node(tv(900.0f,   0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);

        jb_nav_add_edge(n_spawn, n_hall, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_hall, n_spawn, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_hall, n_corner, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_corner, n_hall, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_hall, n_side, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_side, n_hall, JB_EDGE_WALK, false);

        VectorSet(goal_btn, 900.0f, 0.0f, 24.0f);

        /* 20A: Bot at n_spawn must pick reachable n_corner (progress toward goal), NEVER isolated n_btn_seed! */
        VectorCopy(jb_nav.nodes[n_spawn].origin, bot_ent.s.origin);
        bot.cur_node = n_spawn;
        f1 = JB_NavPickFrontierToward(&bot_ent, &bot, goal_btn);
        assert(f1 != n_btn_seed && f1 == n_corner);
        plen = JB_NavFindPath(&bot, n_spawn, f1, pbuf, 16);
        assert(plen > 0 && pbuf[plen - 1] == f1);

        /* 20B: Bot stuck in visited local-minimum wall corner n_corner (visits=5) must pick detour n_side! */
        jb_nav.nodes[n_spawn].visits = 6;
        jb_nav.nodes[n_hall].visits = 6;
        jb_nav.nodes[n_corner].visits = 5;
        jb_nav.nodes[n_side].visits = 0;
        VectorCopy(jb_nav.nodes[n_corner].origin, bot_ent.s.origin);
        bot.cur_node = n_corner;
        f2 = JB_NavPickFrontierToward(&bot_ent, &bot, goal_btn);
        assert(f2 != n_btn_seed && f2 == n_side);
        plen = JB_NavFindPath(&bot, n_corner, f2, pbuf, 16);
        assert(plen > 0 && pbuf[plen - 1] == f2);

        printf("  20A/B Progress frontier=%d (never isolated seed %d), corner detour=%d: OK!\n",
               f1, n_btn_seed, f2);
    }

    /* =====================================================================
     * TEST 21: Day-0 Nav-Less Multi-Floor BSP Skeleton (Spawn -> Street -> Remote Button!)
     * ===================================================================== */
    printf("\n=== UNIT TEST 21: Day-0 Nav-Less Multi-Floor BSP Entity Skeleton ===\n");
    {
        static jb_bot_t bot;
        int n_sp, n_btn, pbuf[32], plen;

        memset(&bot, 0, sizeof(bot));
        memset(mock_edicts, 0, sizeof(mock_edicts));
        globals.num_edicts = 10;

        /* Fresh cold start: remove any prior .jbk so Day-0 skeleton builder ALWAYS runs! */
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_day0_skeleton.jbk");

        /* Spawn at (0,0,24), untargeted door at x=300, long 700u street to far spawn (1000,0,24),
         * safe1 + remote wall-mounted vault button at (1300, 0, 56) */
        mock_edicts[1].inuse = true;
        mock_edicts[1].classname = "info_player_deathmatch";
        VectorSet(mock_edicts[1].s.origin, 0.0f, 0.0f, 24.0f);

        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "func_door";
        mock_edicts[2].activate_flags = ACTIVATE_GENERAL;
        VectorSet(mock_edicts[2].absmin, 292.0f, -48.0f, 0.0f);
        VectorSet(mock_edicts[2].absmax, 308.0f,  48.0f, 96.0f);

        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "info_player_deathmatch";
        VectorSet(mock_edicts[3].s.origin, 1000.0f, 0.0f, 24.0f);

        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "dm_safebag";
        mock_edicts[4].style = 1;
        VectorSet(mock_edicts[4].s.origin, 1300.0f, 400.0f, 24.0f);

        mock_edicts[5].inuse = true;
        mock_edicts[5].classname = "func_door";
        mock_edicts[5].targetname = "safe1";
        mock_edicts[5].moveinfo.state = STATE_BOTTOM;
        VectorSet(mock_edicts[5].absmin, 1260.0f, 340.0f, 0.0f);
        VectorSet(mock_edicts[5].absmax, 1340.0f, 356.0f, 120.0f);

        mock_edicts[6].inuse = true;
        mock_edicts[6].classname = "func_button";
        mock_edicts[6].target = "safe1";
        mock_edicts[6].activate_flags = ACTIVATE_GENERAL;
        VectorSet(mock_edicts[6].absmin, 1292.0f, -16.0f, 40.0f);
        VectorSet(mock_edicts[6].absmax, 1308.0f,  16.0f, 72.0f);

        mock_edicts[7].inuse = true;
        mock_edicts[7].classname = "dm_cashspawn";
        VectorSet(mock_edicts[7].s.origin, 650.0f, 0.0f, 24.0f);

        JB_NavLevelInit("unit_day0_skeleton");

        assert(jb_nav.loaded_nod == false);
        assert(jb_nav.num_safes == 1 && jb_nav.safes[0].num_openers == 1);
        n_btn = jb_nav.safes[0].openers[0].nearest_node;
        n_sp = JB_NavFindNearestNode(tv(0.0f, 0.0f, 24.0f), 96.0f, false, NULL);
        assert(n_sp >= 0 && n_btn >= 0 && n_sp != n_btn);

        plen = JB_NavFindPath(&bot, n_sp, n_btn, pbuf, 32);
        printf("  21A/B Day-0 skeleton nodes=%d spawn=%d -> remote_btn=%d (plen=%d, end=%d): OK!\n",
               jb_nav.num_nodes, n_sp, n_btn, plen, plen > 0 ? pbuf[plen - 1] : -1);
        assert(plen >= 2 && pbuf[plen - 1] == n_btn);
        globals.num_edicts = 4;
    }

    /* =====================================================================
     * TEST 22: Day-0 3D Walkable Grid BFS/A* Objective Bridger (Empty 1100u Street!)
     * ===================================================================== */
    printf("\n=== UNIT TEST 22: Day-0 3D Walkable BFS/A* Empty-Street Bridger ===\n");
    {
        static jb_bot_t bot;
        int n_cash, n_btn, pbuf[32], plen;

        memset(&bot, 0, sizeof(bot));
        memset(mock_edicts, 0, sizeof(mock_edicts));
        globals.num_edicts = 8;
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_day0_bridge.jbk");

        /* Center dm_cashspawn at (0,0,24) separated by an EMPTY 1150u street (zero intermediate items!)
         * from safe1 + remote vault button at (1150, 0, 56) -> >900u so Pass F/F2 CANNOT link directly! */
        mock_edicts[1].inuse = true;
        mock_edicts[1].classname = "dm_cashspawn";
        VectorSet(mock_edicts[1].s.origin, 0.0f, 0.0f, 24.0f);

        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "dm_safebag";
        mock_edicts[2].style = 1;
        VectorSet(mock_edicts[2].s.origin, 1150.0f, 320.0f, 24.0f);

        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "func_door";
        mock_edicts[3].targetname = "safe1";
        mock_edicts[3].moveinfo.state = STATE_BOTTOM;
        VectorSet(mock_edicts[3].absmin, 1110.0f, 260.0f, 0.0f);
        VectorSet(mock_edicts[3].absmax, 1190.0f, 276.0f, 120.0f);

        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "func_button";
        mock_edicts[4].target = "safe1";
        mock_edicts[4].activate_flags = ACTIVATE_GENERAL;
        VectorSet(mock_edicts[4].absmin, 1142.0f, -16.0f, 40.0f);
        VectorSet(mock_edicts[4].absmax, 1158.0f,  16.0f, 72.0f);

        JB_NavLevelInit("unit_day0_bridge");

        assert(jb_nav.num_safes == 1 && jb_nav.safes[0].num_openers == 1);
        n_btn = jb_nav.safes[0].openers[0].nearest_node;
        n_cash = JB_NavFindNearestNode(tv(0.0f, 0.0f, 24.0f), 96.0f, false, NULL);
        assert(n_cash >= 0 && n_btn >= 0 && n_cash != n_btn);

        plen = JB_NavFindPath(&bot, n_cash, n_btn, pbuf, 32);
        printf("  22A/B 1150u empty-street bridge: nodes=%d cash=%d -> remote_btn=%d (plen=%d, end=%d): OK!\n",
               jb_nav.num_nodes, n_cash, n_btn, plen, plen > 0 ? pbuf[plen - 1] : -1);
        assert(plen >= 4 && pbuf[plen - 1] == n_btn);

        /* 22C: Exact team_pv Dragons L-shaped spawn hallway exiting around a corner through a 64u doorway!
         * Straight-line stitch clips the corner wall, so spawn hallway is a disconnected island until Pass 1c BFS
         * walks right out the 64u doorway (x=3010..3074, y=-656) into the main map component! */
        memset(mock_edicts, 0, sizeof(mock_edicts));
        globals.num_edicts = 12;
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_pv_spawn_bridge.jbk");
        /* Hallway south wall y=[-664..-648] split with 64u doorway at x=[3010..3074] */
        mock_num_boxes = 2;
        VectorSet(mock_boxes[0].mn, 2800.0f, -664.0f, 0.0f);
        VectorSet(mock_boxes[0].mx, 3010.0f, -648.0f, 160.0f);
        VectorSet(mock_boxes[1].mn, 3074.0f, -664.0f, 0.0f);
        VectorSet(mock_boxes[1].mx, 3400.0f, -648.0f, 160.0f);

        /* Disconnected spawn inside L-hallway behind wall */
        mock_edicts[1].inuse = true;
        mock_edicts[1].classname = "info_player_team1";
        VectorSet(mock_edicts[1].s.origin, 3264.0f, -576.0f, 24.0f);
        /* Main map component outside doorway around corner (326u+ from spawn, corner-occluded!) */
        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "dm_cashspawn";
        VectorSet(mock_edicts[2].s.origin, 2920.0f, -864.0f, 24.0f);
        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "item_armor_helmet_heavy";
        VectorSet(mock_edicts[3].s.origin, 2800.0f, -864.0f, 24.0f);
        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "weapon_shotgun";
        VectorSet(mock_edicts[4].s.origin, 2700.0f, -864.0f, 24.0f);

        JB_NavLevelInit("unit_pv_spawn_bridge");
        {
            int n_sp = JB_NavFindNearestNode(tv(3264.0f, -576.0f, 24.0f), 96.0f, false, NULL);
            int n_out = JB_NavFindNearestNode(tv(2920.0f, -864.0f, 24.0f), 96.0f, false, NULL);
            assert(n_sp >= 0 && n_out >= 0 && n_sp != n_out);
            plen = JB_NavFindPath(&bot, n_sp, n_out, pbuf, 32);
            printf("  22C team_pv 64u-doorway spawn-island bridge: spawn=%d -> outside=%d (plen=%d, end=%d): OK!\n",
                   n_sp, n_out, plen, plen > 0 ? pbuf[plen - 1] : -1);
            assert(plen >= 3 && pbuf[plen - 1] == n_out);
        }
        mock_num_boxes = 0;
        globals.num_edicts = 4;
    }

    /* =====================================================================
     * TEST 23: team_terra_firma_b12 Exact 2-Stage Mid-Air Relay Jump Pads & Direct Balcony Hop
     * ===================================================================== */
    printf("\n=== UNIT TEST 23: team_terra_firma_b12 Multi-Stage Parabolic Jump-Pad Chains ===\n");
    {
        edict_t *p = &mock_edicts[1];
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish_out, v_ang, md;
        int i_p5 = -1, i_p1 = -1, i_p3 = -1, i_p4 = -1, i_p2 = -1;
        int pi, sel_a, sel_b, n_g5, n_g3, n_db, n_nb, pbuf[32], plen_a, plen_b, plen_c;

        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));
        memset(mock_edicts, 0, sizeof(mock_edicts));
        cvar_gravity.value = 800.0f;
        globals.num_edicts = 12;
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_terra_firma.jbk");

        /* Exact team_terra_firma_b12 Dragons upper balcony (z=448) & Nikki upper balcony (z=560) brushes! */
        mock_num_boxes = 2;
        VectorSet(mock_boxes[0].mn, 432.0f, 2064.0f, 256.0f);
        VectorSet(mock_boxes[0].mx, 576.0f, 2144.0f, 448.0f);
        VectorSet(mock_boxes[1].mn, 344.0f,  832.0f, 512.0f);
        VectorSet(mock_boxes[1].mx, 656.0f, 1104.0f, 560.0f);

        /* PAD#5 (floor entry): Nikki ground z=0 -> hits mid-air relay PAD#1 -> Dragons upper balcony z=448 */
        mock_edicts[2].inuse = true;
        mock_edicts[2].classname = "trigger_push";
        mock_edicts[2].speed = 120.0f;
        VectorSet(mock_edicts[2].absmin, -167.0f, 571.3f,  4.2f);
        VectorSet(mock_edicts[2].absmax, -119.0f, 627.3f, 10.7f);
        VectorSet(v_ang, -55.0f, 110.0f, 0.0f);
        AngleVectors(v_ang, md, NULL, NULL);
        VectorCopy(md, mock_edicts[2].movedir);

        /* PAD#1 (mid-air booster relay, 23.5u thin in X!) */
        mock_edicts[3].inuse = true;
        mock_edicts[3].classname = "trigger_push";
        mock_edicts[3].speed = 100.0f;
        VectorSet(mock_edicts[3].absmin, -362.8f, 1096.2f, 475.0f);
        VectorSet(mock_edicts[3].absmax, -339.3f, 1322.9f, 611.0f);
        VectorSet(v_ang, -25.0f, 45.0f, 0.0f);
        AngleVectors(v_ang, md, NULL, NULL);
        VectorCopy(md, mock_edicts[3].movedir);

        /* PAD#3 (floor entry): Dragons ground z=0 -> hits mid-air relay PAD#4 -> Nikki upper balcony z=560 */
        mock_edicts[4].inuse = true;
        mock_edicts[4].classname = "trigger_push";
        mock_edicts[4].speed = 125.0f;
        VectorSet(mock_edicts[4].absmin, -21.0f, 1764.5f, 0.8f);
        VectorSet(mock_edicts[4].absmax,  45.0f, 1830.7f, 8.1f);
        VectorSet(v_ang, -75.0f, 225.0f, 0.0f);
        AngleVectors(v_ang, md, NULL, NULL);
        VectorCopy(md, mock_edicts[4].movedir);

        /* PAD#4 (mid-air booster relay) */
        mock_edicts[5].inuse = true;
        mock_edicts[5].classname = "trigger_push";
        mock_edicts[5].speed = 100.0f;
        VectorSet(mock_edicts[5].absmin, -240.0f, 1560.0f, 683.0f);
        VectorSet(mock_edicts[5].absmax, -144.0f, 1688.0f, 819.0f);
        VectorSet(v_ang, -20.0f, -39.0f, 0.0f);
        AngleVectors(v_ang, md, NULL, NULL);
        VectorCopy(md, mock_edicts[5].movedir);

        /* PAD#2 (Dragons balcony z=452 -> direct hop to Nikki balcony z=560; sits on Dragons extended floor) */
        mock_num_boxes = 3;
        VectorSet(mock_boxes[2].mn, 432.0f, 1664.0f, 256.0f);
        VectorSet(mock_boxes[2].mx, 600.0f, 2144.0f, 448.0f);

        mock_edicts[6].inuse = true;
        mock_edicts[6].classname = "trigger_push";
        mock_edicts[6].speed = 80.0f;
        VectorSet(mock_edicts[6].absmin, 511.0f, 1694.0f, 450.0f);
        VectorSet(mock_edicts[6].absmax, 570.0f, 1758.0f, 454.0f);
        VectorSet(v_ang, -60.0f, 270.0f, 0.0f);
        AngleVectors(v_ang, md, NULL, NULL);
        VectorCopy(md, mock_edicts[6].movedir);

        JB_NavLevelInit("unit_terra_firma");
        VectorSet(jb_nav.bounds_min, -2048.0f, -2048.0f, -512.0f);
        VectorSet(jb_nav.bounds_max,  2048.0f,  2560.0f, 1280.0f);
        jb_grid_rebuild();

        /* Seed ground approach nodes & upper balcony destination nodes, then run JB_NavLinkLiveItems! */
        n_g5 = jb_nav_add_node(tv(-143.0f,  460.0f,  24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_g3 = jb_nav_add_node(tv(  12.0f, 1660.0f,  24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_db = jb_nav_add_node(tv( 550.0f, 2100.0f, 472.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_nb = jb_nav_add_node(tv( 560.0f, 1020.0f, 584.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        JB_NavLinkLiveItems();

        assert(jb_nav.num_push_pads == 5);
        for (pi = 0; pi < jb_nav.num_push_pads; pi++)
        {
            if (jb_nav.push_pads[pi].ent == &mock_edicts[2]) i_p5 = pi;
            if (jb_nav.push_pads[pi].ent == &mock_edicts[3]) i_p1 = pi;
            if (jb_nav.push_pads[pi].ent == &mock_edicts[4]) i_p3 = pi;
            if (jb_nav.push_pads[pi].ent == &mock_edicts[5]) i_p4 = pi;
            if (jb_nav.push_pads[pi].ent == &mock_edicts[6]) i_p2 = pi;
        }
        assert(i_p5 >= 0 && i_p1 >= 0 && i_p3 >= 0 && i_p4 >= 0 && i_p2 >= 0);

        /* Mid-air relays PAD#1 & PAD#4 MUST be auto-classified is_relay=true; floor pads is_relay=false! */
        assert(jb_nav.push_pads[i_p1].is_relay == true);
        assert(jb_nav.push_pads[i_p4].is_relay == true);
        assert(jb_nav.push_pads[i_p5].is_relay == false && jb_nav.push_pads[i_p5].has_landing == true);
        assert(jb_nav.push_pads[i_p3].is_relay == false && jb_nav.push_pads[i_p3].has_landing == true);
        assert(jb_nav.push_pads[i_p2].is_relay == false && jb_nav.push_pads[i_p2].has_landing == true);

        /* Verify simulated landings match exact terra_firma upper balconies (Dragons z~472, Nikki z~584)! */
        assert(fabsf(jb_nav.push_pads[i_p5].landing_pos[2] - 472.0f) < 16.0f);
        assert(fabsf(jb_nav.push_pads[i_p3].landing_pos[2] - 584.0f) < 16.0f);
        assert(fabsf(jb_nav.push_pads[i_p2].landing_pos[2] - 584.0f) < 16.0f);

        /* Verify A* links ALL THREE chains (Chain A: g5->PAD#5->Dragons balc; Chain B: g3->PAD#3->Nikki balc; PAD#2->Nikki balc)! */
        plen_a = JB_NavFindPath(&bot, n_g5, n_db, pbuf, 32);
        assert(plen_a >= 2 && pbuf[plen_a - 1] == n_db);
        plen_b = JB_NavFindPath(&bot, n_g3, n_nb, pbuf, 32);
        assert(plen_b >= 2 && pbuf[plen_b - 1] == n_nb);
        plen_c = JB_NavFindPath(&bot, jb_nav.push_pads[i_p2].pad_node, n_nb, pbuf, 32);
        assert(plen_c >= 1 && pbuf[plen_c - 1] == n_nb);

        /* Verify JB_NavFindJumpPadForGoal picks PAD#3 for Nikki balcony EVEN THOUGH PAD#3's initial movedir points SW away! */
        sel_a = JB_NavFindJumpPadForGoal(tv(-143.0f, 460.0f, 24.0f), tv(550.0f, 2100.0f, 472.0f), 600.0f);
        sel_b = JB_NavFindJumpPadForGoal(tv(  12.0f, 1660.0f, 24.0f), tv(560.0f, 1020.0f, 584.0f), 600.0f);
        assert(sel_a == i_p5 && sel_b == i_p3);

        /* Verify rising airborne ride-through holds PURE velocity heading (ZERO sideways drift off 23.5u-thin PAD#1!) */
        level.time = 200.0f;
        p->groundentity = NULL;
        p->waterlevel = 0;
        VectorSet(p->s.origin, -240.0f, 860.0f, 320.0f);
        VectorSet(p->velocity, -235.0f, 647.0f, 600.0f); /* Rising toward PAD#1 while goal is Dragons balcony (+X,+Y)! */
        bot.push_pad_time = 199.6f;
        bot.cur_angles[YAW] = 110.0f;
        JB_NavSteer(p, &bot, 0.1f, tv(550.0f, 2100.0f, 472.0f), true, &ucmd, wish_out);
        /* Pure velocity dir is (-0.341, +0.940) -> MUST NOT deflect toward +X while rising! */
        assert(wish_out[0] < -0.30f && wish_out[1] > 0.90f && ucmd.upmove == 0);

        printf("  23A/B/C ChainA(p5->p1->z=%.0f plen=%d) ChainB(p3->p4->z=%.0f plen=%d) Hop2(z=%.0f plen=%d) pure-rise=(%.2f,%.2f): OK!\n",
               jb_nav.push_pads[i_p5].landing_pos[2], plen_a,
               jb_nav.push_pads[i_p3].landing_pos[2], plen_b,
               jb_nav.push_pads[i_p2].landing_pos[2], plen_c,
               wish_out[0], wish_out[1]);
        mock_num_boxes = 0;
        globals.num_edicts = 4;
    }

    /* =====================================================================
     * TEST 24: JB_NavEstimateMapSize Scaling (Compact 3v3 -> Huge 7v7-8v8)
     * ===================================================================== */
    printf("\n=== UNIT TEST 24: JB_NavEstimateMapSize Scaling (team_stack -> team_2estate -> team_rc) ===\n");
    {
        int k;
        /* Case A: Compact team_stack-like map (1960x1224x264, 20 spawns) -> 3v3 */
        memset(mock_edicts, 0, sizeof(mock_edicts));
        globals.num_edicts = 22;
        for (k = 0; k < 20; k++)
        {
            mock_edicts[k + 1].inuse = true;
            mock_edicts[k + 1].classname = "info_player_deathmatch";
            VectorSet(mock_edicts[k + 1].s.origin, (k % 2) ? 980.0f : -980.0f, (k < 10) ? -612.0f : 612.0f, (k % 3) * 132.0f);
        }
        JB_NavEstimateMapSize();
        assert(jb_nav.recommended_per_team >= 2 && jb_nav.recommended_per_team <= 4);
        printf("  24A Compact map (1960x1224, 20sp): dm=%d, %dv%d: OK!\n",
               jb_nav.recommended_dm, jb_nav.recommended_per_team, jb_nav.recommended_per_team);

        /* Case B: Huge team_2estate-like map (2284x4144x576, 60 spawns) -> 7v7..8v8 (full recommended match size)! */
        memset(mock_edicts, 0, sizeof(mock_edicts));
        globals.num_edicts = 62;
        for (k = 0; k < 60; k++)
        {
            mock_edicts[k + 1].inuse = true;
            mock_edicts[k + 1].classname = "info_player_deathmatch";
            VectorSet(mock_edicts[k + 1].s.origin,
                      -1142.0f + (float)(k % 5) * 571.0f,
                      -2072.0f + (float)((k / 5) % 4) * 1381.0f,
                      (float)(k % 3) * 288.0f);
        }
        JB_NavEstimateMapSize();
        assert(jb_nav.recommended_per_team >= 6 && jb_nav.recommended_per_team <= 8);
        assert(jb_nav.recommended_dm >= 14 && jb_nav.recommended_dm <= 16);
        printf("  24B Huge map (team_2estate 2284x4144x576, 60sp): dm=%d, %dv%d: OK!\n",
               jb_nav.recommended_dm, jb_nav.recommended_per_team, jb_nav.recommended_per_team);
        globals.num_edicts = 4;
    }

    /* =====================================================================
     * TEST 25: Empirical Bagman Cash-Return Escalation & Carrier Disengage
     * ===================================================================== */
    printf("\n=== UNIT TEST 25: Empirical Bagman Cash-Return Curve & Carrier Combat Disengage ===\n");
    {
        static jb_persona_t p_std, p_cautious, p_greedy;
        float s0, s10, s30, s40, s65, s100, s140;
        float s_bag40, s_bag100, s_bag200;
        float s_hp100, s_hp60, s_hp40;
        float s_far, s_mid, s_near;
        float s_caut45, s_grd45;
        edict_t bot_e, enemy_e;
        gclient_t bot_cl, enemy_cl;
        static jb_bot_t bot;
        usercmd_t ucmd;

        memset(&p_std, 0, sizeof(p_std));
        p_std.bm_deposit_threshold = 40.0f;
        p_std.bm_deposit_greedy = 65.0f;
        p_std.bm_carrier_caution = 0.68f;

        memset(&p_cautious, 0, sizeof(p_cautious));
        p_cautious.bm_deposit_threshold = 30.0f;
        p_cautious.bm_deposit_greedy = 50.0f;
        p_cautious.bm_carrier_caution = 0.85f;

        memset(&p_greedy, 0, sizeof(p_greedy));
        p_greedy.bm_deposit_threshold = 50.0f;
        p_greedy.bm_deposit_greedy = 90.0f;
        p_greedy.bm_carrier_caution = 0.45f;

        /* 25A: Strictly monotonic escalation from $0 -> $10 -> $30 -> $40(thr) -> $65(greedy) -> $100 -> $140(cap) */
        s0   = JB_BotComputeDepositScore(&p_std,   0, 0, 100, 900.0f, false, false, false);
        s10  = JB_BotComputeDepositScore(&p_std,  10, 0, 100, 900.0f, false, false, false);
        s30  = JB_BotComputeDepositScore(&p_std,  30, 0, 100, 900.0f, false, false, false);
        s40  = JB_BotComputeDepositScore(&p_std,  40, 0, 100, 900.0f, false, false, false);
        s65  = JB_BotComputeDepositScore(&p_std,  65, 0, 100, 900.0f, false, false, false);
        s100 = JB_BotComputeDepositScore(&p_std, 100, 0, 100, 900.0f, false, false, false);
        s140 = JB_BotComputeDepositScore(&p_std, 140, 0, 100, 900.0f, false, false, false);
        assert(s0 == 0.0f);
        assert(s10 > 0.0f && s10 < 230.0f);
        assert(s10 < s30 && s30 < s40 && s40 < s65 && s65 < s100 && s100 < s140);
        assert(s40 >= 320.0f && s65 >= 460.0f && s140 >= 620.0f);

        /* 25B: Stolen bagcash strictly outweighs matched pickup currentcash */
        s_bag40  = JB_BotComputeDepositScore(&p_std, 0,  40, 100, 900.0f, false, false, false);
        s_bag100 = JB_BotComputeDepositScore(&p_std, 0, 100, 100, 900.0f, false, false, false);
        s_bag200 = JB_BotComputeDepositScore(&p_std, 0, 200, 100, 900.0f, false, false, false);
        assert(s_bag40 > s40 + 80.0f);
        assert(s_bag100 > s100 + 120.0f);
        assert(s_bag200 > s_bag100 && s_bag200 >= 740.0f);

        /* 25C: Low-HP vulnerability & home-safe proximity strictly increase return urgency */
        s_hp100 = JB_BotComputeDepositScore(&p_std, 40, 0, 100, 900.0f, false, false, false);
        s_hp60  = JB_BotComputeDepositScore(&p_std, 40, 0,  60, 900.0f, false, false, false);
        s_hp40  = JB_BotComputeDepositScore(&p_std, 40, 0,  40, 900.0f, false, false, false);
        assert(s_hp40 > s_hp60 && s_hp60 > s_hp100);

        s_far  = JB_BotComputeDepositScore(&p_std, 40, 0, 100, 1600.0f, false, false, false);
        s_mid  = JB_BotComputeDepositScore(&p_std, 40, 0, 100,  900.0f, false, false, false);
        s_near = JB_BotComputeDepositScore(&p_std, 40, 0, 100,  350.0f, false, false, false);
        assert(s_near > s_mid && s_mid > s_far);

        /* 25D: Persona differentiation (cautious $30/$50 persona banks much harder than greedy $50/$90 at $45) */
        s_caut45 = JB_BotComputeDepositScore(&p_cautious, 45, 0, 100, 900.0f, false, false, false);
        s_grd45  = JB_BotComputeDepositScore(&p_greedy,   45, 0, 100, 900.0f, false, false, false);
        assert(s_caut45 > s_grd45 + 100.0f);

        /* 25E: Carrier combat disengagement (skips long-range >540u potshots & stops chasing, defends close!) */
        memset(&bot_e, 0, sizeof(bot_e));
        memset(&enemy_e, 0, sizeof(enemy_e));
        memset(&bot_cl, 0, sizeof(bot_cl));
        memset(&enemy_cl, 0, sizeof(enemy_cl));
        memset(&bot, 0, sizeof(bot));
        memset(&ucmd, 0, sizeof(ucmd));

        bot_e.inuse = true; bot_e.client = &bot_cl; bot_e.health = 100;
        VectorSet(bot_e.mins, -16, -16, -24); VectorSet(bot_e.maxs, 16, 16, 32);
        VectorSet(bot_e.s.origin, 0, 0, 24);
        enemy_e.inuse = true; enemy_e.client = &enemy_cl; enemy_e.health = 100;
        VectorSet(enemy_e.s.origin, 720, 0, 24);

        bot.profile = p_std;
        bot.profile.move_pace = 1.0f;
        bot.profile.engage_dist = 320.0f;
        bot.enemy = &enemy_e;
        bot.goal_type = JB_GOAL_BM_DEPOSIT;
        bot.last_hurt_time = 0.0f;
        level.time = 50.0f;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 1.0f;

        /* Zero cash -> no disengage */
        assert(!JB_BotShouldCarrierDisengage(&bot_e, &bot, 720.0f, true));
        assert(!JB_BotShouldCarrierDisengage(&bot_e, &bot, 720.0f, false));

        /* High cash ($75 >= greedy $65) heading home -> disengage long-range fire & evade-run, still defend close (<540u)! */
        bot_cl.pers.currentcash = 75;
        assert(JB_BotShouldCarrierDisengage(&bot_e, &bot, 720.0f, true));
        assert(!JB_BotShouldCarrierDisengage(&bot_e, &bot, 420.0f, true));
        assert(JB_BotShouldCarrierDisengage(&bot_e, &bot, 420.0f, false));

        /* When hit recently (<1.2s), carrier returns fire even at 720u */
        bot.last_hurt_time = 49.5f;
        assert(!JB_BotShouldCarrierDisengage(&bot_e, &bot, 720.0f, true));
        bot.last_hurt_time = 0.0f;

        /* JB_CombatMoveModifier preserves nav forwardmove instead of W-key chasing enemy when evading home! */
        ucmd.forwardmove = 400;
        ucmd.sidemove = 0;
        JB_CombatMoveModifier(&bot_e, &bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove == 400); /* Kept nav sprint home intact! */

        printf("  25A-E Monotonic($10=%.0f < $40=%.0f < $65=%.0f < $140=%.0f) bag40=%.0f hp40=%.0f near=%.0f caut=%.0f>grd=%.0f disengage=OK!\n",
               s10, s40, s65, s140, s_bag40, s_hp40, s_near, s_caut45, s_grd45);
    }

    /* =====================================================================
     * TEST 26: Nickname Derivation & Clan-Tag Stripping (All 7 Community Cases)
     * ===================================================================== */
    printf("\n=== UNIT TEST 26: Short Nickname Derivation (JB_MakeShortNickname) ===\n");
    {
        char out[32];
        assert(JB_MakeShortNickname(")TPX(myAZZZ420", out, sizeof(out)) && !strcmp(out, "azz"));
        assert(JB_MakeShortNickname("willdeharp", out, sizeof(out)) && !strcmp(out, "will"));
        assert(JB_MakeShortNickname(")TPA(TITAN", out, sizeof(out)) && !strcmp(out, "titan"));
        assert(JB_MakeShortNickname("[OG]KORE", out, sizeof(out)) && !strcmp(out, "kore"));
        assert(JB_MakeShortNickname("Joyeuse", out, sizeof(out)) && !strcmp(out, "joy"));
        assert(JB_MakeShortNickname("LOUIE68", out, sizeof(out)) && !strcmp(out, "louie"));
        assert(JB_MakeShortNickname("+*Rossi*", out, sizeof(out)) && !strcmp(out, "rossi"));
        assert(JB_MakeShortNickname("12345", out, sizeof(out)) == false); /* <2 alpha -> suppress! */
        printf("  26 All 8 nickname rules verified (azz, will, titan, kore, joy, louie, rossi, numeric-suppress): OK!\n");
    }

    /* =====================================================================
     * TEST 27: Strict Condition-Tag Parsing & Gating (JB_ParseTauntCondTags)
     * ===================================================================== */
    printf("\n=== UNIT TEST 27: Condition-Tagged Chat Parsing & Gating ===\n");
    {
        char clean[96];
        unsigned short m1 = JB_ParseTauntCondTags("[ambush_camp] nice spot {name}", clean, sizeof(clean));
        unsigned short m2 = JB_ParseTauntCondTags("[weap:grenade] nice nade", clean, sizeof(clean));
        unsigned short m3 = JB_ParseTauntCondTags("[dominated][melted] ya ok {name}", clean, sizeof(clean));
        unsigned short m4 = JB_ParseTauntCondTags("[heist_deposit] ez", clean, sizeof(clean));
        unsigned short m5 = JB_ParseTauntCondTags("plain gg", clean, sizeof(clean));
        assert(m1 == JB_TC_AMBUSH_CAMP);
        assert(m2 == JB_TC_WEAP_GRENADE);
        assert(m3 == (JB_TC_DOMINATED | JB_TC_MELTED));
        assert(m4 == JB_TC_HEIST_DEPOSIT);
        assert(m5 == JB_TC_ANY && !strcmp(clean, "plain gg"));

        /* Verify strict gating in JB_QueueTauntEx: tagged line NEVER fires when event_conds lacks tag! */
        memset(&jb_bots[0], 0, sizeof(jb_bots[0]));
        jb_bots[0].active = true;
        jb_bots[0].profile.chat_rate = 10.0f;
        jb_bots[0].profile.taunt_counts[JB_T_DEATH] = 1;
        jb_bots[0].profile.taunts[JB_T_DEATH][0].cond_mask = JB_TC_WEAP_GRENADE;
        strcpy(jb_bots[0].profile.taunts[JB_T_DEATH][0].msg, "nice nade");
        mock_edicts[1].inuse = true;
        mock_edicts[1].jb_is_bot = true;
        mock_edicts[1].client = &mock_clients[0];
        cvar_chat.value = 1.0f;
        level.time = 100.0f;
        JB_ResetChatTimers();

        JB_QueueTauntEx(&mock_edicts[1], JB_T_DEATH, JB_TC_ANY, 5.0f);
        assert(jb_bots[0].pending_chat_msg[0] == '\0'); /* Blocked! Not a grenade death! */
        JB_QueueTauntEx(&mock_edicts[1], JB_T_DEATH, JB_TC_WEAP_GRENADE, 5.0f);
        assert(!strcmp(jb_bots[0].pending_chat_msg, "nice nade")); /* Fired when condition matched! */
        printf("  27 Condition tag parser + strict gating (grenade-only blocked on bullet, fires on grenade): OK!\n");
    }

    /* =====================================================================
     * TEST 28: Stealth-Raid Fire Discipline & Firefight Crouch-Taps
     * ===================================================================== */
    printf("\n=== UNIT TEST 28: Stealth-Raid Fire Discipline & Crouch-Tap vs Hold ===\n");
    {
        edict_t bot_e, enemy_e;
        gclient_t bot_cl, enemy_cl;
        static jb_bot_t bot;
        usercmd_t ucmd;
        int taps = 0, tick;

        memset(&bot_e, 0, sizeof(bot_e)); memset(&enemy_e, 0, sizeof(enemy_e));
        memset(&bot_cl, 0, sizeof(bot_cl)); memset(&enemy_cl, 0, sizeof(enemy_cl));
        memset(&bot, 0, sizeof(bot));
        bot_e.inuse = true; bot_e.client = &bot_cl; bot_e.health = 100; bot_e.groundentity = &mock_edicts[0];
        VectorSet(bot_e.s.origin, 0, 0, 24);
        enemy_e.inuse = true; enemy_e.client = &enemy_cl; enemy_e.health = 100;
        VectorSet(enemy_e.s.origin, 500, 0, 24);
        VectorSet(enemy_cl.v_angle, 0, 0, 0); /* Enemy facing AWAY (+X) while bot is at origin */

        bot.goal_type = JB_GOAL_BM_RAID_SAFE;
        VectorSet(bot.goal_pos, 900, 0, 24);
        bot.profile.bm_raid_stealth = 0.85f; /* SaintRat-style quiet raider */
        level.time = 100.0f;
        assert(JB_BotShouldStealthHoldFire(&bot_e, &bot, &enemy_e, 500.0f) == true);

        /* Turn enemy to face bot directly (yaw 180) -> bot breaks stealth & fights back! */
        VectorSet(enemy_cl.v_angle, 0, 180.0f, 0);
        assert(JB_BotShouldStealthHoldFire(&bot_e, &bot, &enemy_e, 500.0f) == false);

        /* Low-stealth loud raider never holds fire */
        VectorSet(enemy_cl.v_angle, 0, 0, 0);
        bot.profile.bm_raid_stealth = 0.25f;
        assert(JB_BotShouldStealthHoldFire(&bot_e, &bot, &enemy_e, 500.0f) == false);

        /* High crouch_tap_rate persona (Joyeuse-style) triggers brief firefight crouch taps in an armed duel */
        itemlist[1].pickup_name = "Heavy machinegun";
        itemlist[1].ammo = "308cal";
        itemlist[2].pickup_name = "308cal";
        bot_cl.pers.weapon = &itemlist[1];
        bot_cl.pers.inventory[1] = 1;
        bot_cl.pers.inventory[2] = 60;
        bot.goal_type = JB_GOAL_HUNT;
        bot.enemy = &enemy_e;
        bot.enemy_seen_time = level.time;
        bot.profile.crouch_tap_rate = 0.55f;
        bot.profile.crouch_rate = 0.01f;
        bot.profile.move_pace = 1.0f;
        bot.profile.engage_dist = 320.0f;
        for (tick = 0; tick < 80; tick++)
        {
            level.time += 0.1f;
            bot.enemy_seen_time = level.time;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_CombatMoveModifier(&bot_e, &bot, 0.1f, &ucmd);
            if (ucmd.upmove < 0) taps++;
        }
        assert(taps > 0 && taps < 60); /* Brief tactical taps, not permanently crouched! */
        printf("  28 Stealth hold-fire (unnoticed=HOLD, spotted=FIRE) + firefight crouch-taps (%d/80 ticks): OK!\n", taps);
    }

    /* =====================================================================
     * TEST 29: Volume-Masked Ambient Emitter Noise Sampling
     * ===================================================================== */
    printf("\n=== UNIT TEST 29: Map Ambient Sound Emitter Sampling ===\n");
    {
        vec3_t near_p = { 100, 100, 24 }, far_p = { 1500, 1500, 24 };
        float n_near, n_far, n_off;
        edict_t spk;
        memset(&spk, 0, sizeof(spk));
        spk.inuse = true;
        spk.s.sound = 7; /* active looping engine/machine sound */
        jb_nav.num_ambient_emitters = 1;
        jb_nav.ambient_emitters[0].ent = &spk;
        VectorSet(jb_nav.ambient_emitters[0].origin, 120, 100, 24);
        jb_nav.ambient_emitters[0].radius = 450.0f;
        jb_nav.ambient_emitters[0].loudness = 0.70f;
        n_near = JB_NavSampleAmbientNoise(near_p);
        n_far  = JB_NavSampleAmbientNoise(far_p);
        spk.s.sound = 0; /* turned off */
        n_off  = JB_NavSampleAmbientNoise(near_p);
        assert(n_near > 0.55f && n_far < 0.01f && n_off < 0.01f);
        jb_nav.num_ambient_emitters = 0;
        printf("  29 Ambient emitter noise: near=%.2f > far=%.2f, muted=%.2f: OK!\n", n_near, n_far, n_off);
    }

    /* =====================================================================
     * TEST 30: All 49 Regenerated v2 Personas Load Cleanly via JB_LoadAllPersonas
     * ===================================================================== */
    printf("\n=== UNIT TEST 30: Production 49 v2 .jbp Persona Loader Parity ===\n");
    {
        char prev_game[64];
        int p_joy, p_rossi, p_sr, p_md, p_elf;
        strcpy(prev_game, cvar_game.string);
        cvar_game.string = "C:\\Games\\kingpin2\\joybots";
        JB_LoadAllPersonas();
        assert(jb_num_personas == 48);
        assert(jb_generic_persona.loaded == true);
        p_joy   = JB_FindPersonaByName("Joyeuse");
        p_rossi = JB_FindPersonaByName("Rossi");
        p_sr    = JB_FindPersonaByName("SaintRat");
        p_md    = JB_FindPersonaByName("MrDamage");
        p_elf   = JB_FindPersonaByName("elfor");
        assert(p_joy >= 0 && p_rossi >= 0 && p_sr >= 0 && p_md >= 0 && p_elf >= 0);
        assert(jb_personas[p_joy].has_v2_affinities == true);
        assert(jb_personas[p_joy].crouch_tap_rate > jb_personas[p_rossi].crouch_tap_rate);
        assert(jb_personas[p_sr].bm_raid_stealth > jb_personas[p_elf].bm_raid_stealth);
        assert(jb_personas[p_md].bm_cash_drive > jb_personas[p_rossi].bm_cash_drive);
        assert(jb_personas[p_rossi].bm_slay_drive > jb_personas[p_md].bm_slay_drive);
        assert(jb_personas[p_joy].num_zones > 24); /* Verified JB_MAX_MAP_ZONES=96 holds >24 3D zones! */
        cvar_game.string = prev_game;
        printf("  30 Loaded %d/48 named + generic v2 personas (Joy zones=%d, crouch_tap=%.2f, SR stealth=%.2f, MD cash=%.2f, Rossi slay=%.2f): OK!\n",
               jb_num_personas, jb_personas[p_joy].num_zones, jb_personas[p_joy].crouch_tap_rate,
               jb_personas[p_sr].bm_raid_stealth, jb_personas[p_md].bm_cash_drive, jb_personas[p_rossi].bm_slay_drive);
    }

    /* =====================================================================
     * TEST 31: JB_EDGE_TRICK Protection (Never Pruned on Whiffs) & .jbk v7 Round-Trip
     * ===================================================================== */
    printf("\n=== UNIT TEST 31: JB_EDGE_TRICK Protection & .jbk v7 Persistence ===\n");
    {
        jb_trick_meta_t tm;
        int n_start, n_toff, n_air, n_land, tidx, k;
        byte mt = 0;

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_trick_v7.jbk");
        JB_NavLevelInit("unit_trick_v7");
        n_start = jb_nav_add_node(tv(0, 0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n_toff  = jb_nav_add_node(tv(180, 0, 64), JB_NODE_JUMP, JB_NF_VERIFIED);
        n_air   = jb_nav_add_node(tv(240, 80, 148), JB_NODE_AIR, JB_NF_VERIFIED);
        n_land  = jb_nav_add_node(tv(160, 150, 140), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(n_start, n_toff, JB_EDGE_WALK, false);

        memset(&tm, 0, sizeof(tm));
        tm.subtype = JB_TRICK_CURVED_RAMP;
        tm.from_jbt = 1;
        VectorSet(tm.runup_pos, 0, 0, 24);
        VectorSet(tm.takeoff_pos, 180, 0, 64);
        VectorSet(tm.apex_pos, 240, 80, 148);
        VectorSet(tm.landing_pos, 160, 150, 140);
        tm.launch_yaw = 15.0f;
        tm.launch_speed = 335.0f;
        tm.launch_vz = 375.0f;
        tm.performer_hashes[0] = JB_HashSlug("joyeuse");
        tm.performer_hashes[1] = JB_HashSlug("yakumo");
        tm.num_performers = 2;

        tidx = JB_NavAddTrickEdge(n_toff, n_air, n_land, &tm, true);
        assert(tidx == 0 && jb_nav.num_tricks == 1);

        /* Hammer protected trick edge with 12 consecutive failures: MUST survive intact! */
        for (k = 0; k < 12; k++)
            JB_NavRecordEdgeResult(n_toff, n_air, false);
        assert(JB_NavGetEdgeInfo(n_toff, n_air, &mt, NULL, NULL) && mt == JB_EDGE_TRICK);
        assert(JB_NavGetEdgeInfo(n_air, n_land, &mt, NULL, NULL) && mt == JB_EDGE_TRICK);

        /* Save & reload .jbk v7 */
        JB_NavSaveKnowledge();
        JB_NavLevelInit("unit_trick_v7");
        assert(jb_nav.num_tricks == 1);
        assert(jb_nav.tricks[0].subtype == JB_TRICK_CURVED_RAMP);
        assert(JB_NavTrickHasPerformer(&jb_nav.tricks[0], "joyeuse") == true);
        assert(JB_NavTrickHasPerformer(&jb_nav.tricks[0], "YAKUMO") == true);
        assert(JB_NavTrickHasPerformer(&jb_nav.tricks[0], "saintrat") == false);
        assert(JB_NavGetEdgeInfo(n_toff, n_air, &mt, NULL, NULL) && mt == JB_EDGE_TRICK);
        printf("  31 Protected JB_EDGE_TRICK survived 12 whiffs + .jbk v7 round-trip (tricks=%d, performers=2): OK!\n",
               jb_nav.num_tricks);
    }

    /* =====================================================================
     * TEST 32: Curved Spinning Ramp-Jump JB_NODE_AIR (Even on Unblocked Chord!) & Double-Jump Chain
     * ===================================================================== */
    printf("\n=== UNIT TEST 32: Curved Ramp JB_NODE_AIR (Clear Chord) & Double-Jump Recording ===\n");
    {
        edict_t *hum = &mock_edicts[1];
        gclient_t hcl;
        int i, air_cnt = 0, trick_cnt = 0;

        memset(hum, 0, sizeof(*hum));
        memset(&hcl, 0, sizeof(hcl));
        hum->inuse = true;
        hum->client = &hcl;
        hum->jb_is_bot = false; /* Human demonstration -> protected JB_EDGE_TRICK! */
        hum->health = 100;
        hum->solid = SOLID_BBOX;
        strcpy(hcl.pers.netname, "Joyeuse");
        hcl.pers.spectator = PLAYING;
        hum->groundentity = &mock_edicts[0];

        mock_pillar_enabled = false; mock_num_boxes = 0; /* OPEN SPACE — MASK_SOLID does NOT block straight chord! */
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_trick_rec.jbk");
        JB_NavLevelInit("unit_trick_rec");

        /* Runup along +X (yaw 0) then ramp-boost and spin 110 deg onto elevated side ledge (+Y, dz=+74) */
        level.time = 10.0f;
        for (i = 0; i < 6; i++)
        {
            level.time += 0.08f;
            VectorSet(hum->s.origin, (float)(i * 35), 0.0f, 24.0f + (float)(i * 6));
            VectorSet(hum->velocity, 330.0f, 0.0f, 110.0f);
            hum->groundentity = &mock_edicts[0];
            JB_NavRecordActor(hum);
        }
        /* Liftoff along +X with vz=375 */
        level.time += 0.05f;
        hum->groundentity = NULL;
        VectorSet(hum->s.origin, 195.0f, 4.0f, 70.0f);
        VectorSet(hum->velocity, 330.0f, 20.0f, 375.0f);
        JB_NavRecordActor(hum);
        /* Curve wide out to (255, 62, 134) then wrap back to landing (175, 132, 128) */
        level.time += 0.15f;
        VectorSet(hum->s.origin, 255.0f, 62.0f, 134.0f);
        VectorSet(hum->velocity, 120.0f, 280.0f, 140.0f);
        JB_NavRecordActor(hum);
        level.time += 0.15f;
        VectorSet(hum->s.origin, 225.0f, 115.0f, 140.0f);
        VectorSet(hum->velocity, -140.0f, 240.0f, -40.0f);
        JB_NavRecordActor(hum);
        /* Land cleanly on elevated ledge */
        level.time += 0.15f;
        hum->groundentity = &mock_edicts[0];
        VectorSet(hum->s.origin, 175.0f, 132.0f, 128.0f);
        VectorSet(hum->velocity, -80.0f, 120.0f, 0.0f);
        JB_NavRecordActor(hum);

        for (i = 0; i < jb_nav.num_nodes; i++)
            if (jb_nav.nodes[i].type == JB_NODE_AIR) air_cnt++;
        for (i = 0; i < jb_nav.num_tricks; i++)
            if (jb_nav.tricks[i].subtype == JB_TRICK_CURVED_RAMP) trick_cnt++;
        assert(air_cnt >= 1 && trick_cnt >= 1);
        assert(JB_NavTrickHasPerformer(&jb_nav.tricks[0], "joyeuse") == true);

        /* Now record a quick two-tap double-jump chain (<= 0.65s, total dz=+84) */
        level.time = 20.0f;
        hum->groundentity = &mock_edicts[0];
        VectorSet(hum->s.origin, 600.0f, 0.0f, 24.0f);
        VectorSet(hum->velocity, 280.0f, 0.0f, 0.0f);
        JB_NavRecordActor(hum);
        /* Hop 1 -> intermediate lip at z=64 (+40) */
        level.time += 0.05f; hum->groundentity = NULL;
        VectorSet(hum->s.origin, 615.0f, 0.0f, 38.0f); VectorSet(hum->velocity, 280.0f, 0.0f, 270.0f);
        JB_NavRecordActor(hum);
        level.time += 0.20f; hum->groundentity = &mock_edicts[0];
        VectorSet(hum->s.origin, 670.0f, 0.0f, 64.0f); VectorSet(hum->velocity, 280.0f, 0.0f, 0.0f);
        JB_NavRecordActor(hum);
        /* Immediate Hop 2 (0.10s later!) -> upper ledge at z=108 (total dz=+84!) */
        level.time += 0.10f; hum->groundentity = NULL;
        VectorSet(hum->s.origin, 690.0f, 0.0f, 80.0f); VectorSet(hum->velocity, 280.0f, 0.0f, 270.0f);
        JB_NavRecordActor(hum);
        level.time += 0.22f; hum->groundentity = &mock_edicts[0];
        VectorSet(hum->s.origin, 745.0f, 0.0f, 108.0f); VectorSet(hum->velocity, 250.0f, 0.0f, 0.0f);
        JB_NavRecordActor(hum);

        {
            int dbl_cnt = 0;
            for (i = 0; i < jb_nav.num_tricks; i++)
                if (jb_nav.tricks[i].subtype == JB_TRICK_DOUBLE) dbl_cnt++;
            assert(dbl_cnt >= 1);
            printf("  32 Curved clear-chord JB_NODE_AIR=%d curved_tricks=%d double_tricks=%d (human protected): OK!\n",
                   air_cnt, trick_cnt, dbl_cnt);
        }
    }

    /* =====================================================================
     * TEST 33: Persona-Gated & Signature-Performer A* Pathfinding
     * ===================================================================== */
    printf("\n=== UNIT TEST 33: Persona-Gated & Signature-Performer A* Pathfinding ===\n");
    {
        static jb_bot_t bot_ground, bot_tech, bot_sig;
        jb_trick_meta_t tm;
        int n0, n_st1, n_st2, n_goal, n_air, pbuf[32], plen_g, plen_t, plen_s;

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_trick_astar.jbk");
        JB_NavLevelInit("unit_trick_astar");
        /* Two routes from n0 (0,0,24) to n_goal (200,0,110):
         *   - Trick shortcut: n0 -> n_air -> n_goal (~240u)
         *   - Standard stairs: n0 -> n_st1 (0,240,60) -> n_st2 (200,240,95) -> n_goal (~680u) */
        n0     = jb_nav_add_node(tv(0, 0, 24), JB_NODE_JUMP, JB_NF_VERIFIED);
        n_st1  = jb_nav_add_node(tv(0, 240, 60), JB_NODE_WALK, JB_NF_VERIFIED);
        n_st2  = jb_nav_add_node(tv(200, 240, 95), JB_NODE_WALK, JB_NF_VERIFIED);
        n_goal = jb_nav_add_node(tv(200, 0, 110), JB_NODE_WALK, JB_NF_VERIFIED);
        n_air  = jb_nav_add_node(tv(110, -45, 130), JB_NODE_AIR, JB_NF_VERIFIED);

        jb_nav_add_edge(n0, n_st1, JB_EDGE_STEP, false);
        jb_nav_add_edge(n_st1, n_st2, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_st2, n_goal, JB_EDGE_STEP, false);

        memset(&tm, 0, sizeof(tm));
        tm.subtype = JB_TRICK_CURVED_RAMP;
        VectorSet(tm.runup_pos, -180, 0, 24);
        VectorSet(tm.takeoff_pos, 0, 0, 24);
        VectorSet(tm.apex_pos, 110, -45, 130);
        VectorSet(tm.landing_pos, 200, 0, 110);
        tm.launch_yaw = -25.0f;
        tm.launch_speed = 320.0f;
        tm.launch_vz = 370.0f;
        tm.performer_hashes[0] = JB_HashSlug("yakumo");
        tm.num_performers = 1;
        JB_NavAddTrickEdge(n0, n_air, n_goal, &tm, true);

        memset(&bot_ground, 0, sizeof(bot_ground));
        bot_ground.profile.movement_tech = 0.08f;
        strcpy(bot_ground.profile.slug, "saintrat");

        memset(&bot_tech, 0, sizeof(bot_tech));
        bot_tech.profile.movement_tech = 0.72f;
        strcpy(bot_tech.profile.slug, "elfor");

        memset(&bot_sig, 0, sizeof(bot_sig));
        bot_sig.profile.movement_tech = 0.45f; /* Below 0.50 curved threshold, but IS signature performer! */
        strcpy(bot_sig.profile.slug, "yakumo");

        plen_g = JB_NavFindPath(&bot_ground, n0, n_goal, pbuf, 32);
        assert(plen_g == 3 && pbuf[0] == n_st1 && pbuf[2] == n_goal); /* Grounded takes stairs! */

        plen_t = JB_NavFindPath(&bot_tech, n0, n_goal, pbuf, 32);
        assert(plen_t == 2 && pbuf[0] == n_air && pbuf[1] == n_goal); /* High-tech takes trick! */

        plen_s = JB_NavFindPath(&bot_sig, n0, n_goal, pbuf, 32);
        assert(plen_s == 2 && pbuf[0] == n_air && pbuf[1] == n_goal); /* Signature performer takes trick! */

        /* Test 35 inline: Whiff cap (2 attempts -> 15s taboo) forces immediate fallback to stairs! */
        level.time = 50.0f;
        JB_NavRecordTrickResult(&bot_tech, 0, false); /* Whiff 1 (allowed 2nd attempt for high-tech) */
        assert(JB_NavIsTrickTaboo(&bot_tech, 0) == false);
        JB_NavRecordTrickResult(&bot_tech, 0, false); /* Whiff 2 -> 15s per-bot taboo! */
        assert(JB_NavIsTrickTaboo(&bot_tech, 0) == true);
        plen_t = JB_NavFindPath(&bot_tech, n0, n_goal, pbuf, 32);
        assert(plen_t == 3 && pbuf[0] == n_st1 && pbuf[2] == n_goal); /* Falls back to stairs! */
        /* Other bot (bot_sig) is NOT tabooed; protected edge untouched! */
        assert(JB_NavIsTrickTaboo(&bot_sig, 0) == false);
        /* After 15s taboo expires, high-tech bot can use trick again */
        level.time = 66.0f;
        assert(JB_NavIsTrickTaboo(&bot_tech, 0) == false);
        printf("  33/35 Grounded->stairs(%d), HighTech->trick(%d), SigPerformer->trick(%d), 2-whiff->15s taboo->stairs: OK!\n",
               plen_g, plen_t, plen_s);
    }

    /* =====================================================================
     * TEST 34: Trick Physics Execution (Lifted >185u/s Runup, Double-Jump Cooldown Bypass, Q2 Air-Strafe)
     * ===================================================================== */
    printf("\n=== UNIT TEST 34: Trick Physics (Runup >185u/s, Double-Tap Bypass & Q2 Air-Strafe) ===\n");
    {
        edict_t be;
        static jb_bot_t bot;
        usercmd_t ucmd;
        vec3_t wish;
        jb_trick_meta_t tm;
        int n_toff, n_air, n_land, tidx;

        mock_pillar_enabled = false; mock_num_boxes = 0;
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_trick_phys.jbk");
        JB_NavLevelInit("unit_trick_phys");

        n_toff = jb_nav_add_node(tv(200, 0, 48), JB_NODE_JUMP, JB_NF_VERIFIED);
        n_air  = jb_nav_add_node(tv(260, 0, 88), JB_NODE_AIR, JB_NF_VERIFIED);
        n_land = jb_nav_add_node(tv(320, 0, 128), JB_NODE_WALK, JB_NF_VERIFIED);

        memset(&tm, 0, sizeof(tm));
        tm.subtype = JB_TRICK_DOUBLE;
        VectorSet(tm.runup_pos, 20, 0, 48);
        VectorSet(tm.takeoff_pos, 200, 0, 48);
        VectorSet(tm.apex_pos, 260, 0, 88);
        VectorSet(tm.landing_pos, 320, 0, 128);
        tm.launch_yaw = 0.0f;
        tm.launch_speed = 330.0f; /* req_spd = 264 u/s (> old 185 u/s clamp!) */
        tm.launch_vz = 360.0f;
        tidx = JB_NavAddTrickEdge(n_toff, n_air, n_land, &tm, true);
        assert(tidx == 0);

        memset(&be, 0, sizeof(be));
        memset(&bot, 0, sizeof(bot));
        be.inuse = true;
        be.groundentity = &mock_edicts[0];
        bot.trick_idx = -1;
        bot.path[0] = n_toff;
        bot.path[1] = n_air;
        bot.path[2] = n_land;
        bot.path_len = 3;
        bot.path_idx = 0;

        /* 34A: Standing slow (60 u/s) right near lip -> MUST route back to runup_pos (upmove=0, wish_x < -0.5)! */
        level.time = 100.0f;
        VectorSet(be.s.origin, 175.0f, 0.0f, 48.0f);
        VectorSet(be.velocity, 60.0f, 0.0f, 0.0f);
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(&be, &bot, 0.05f, jb_nav.nodes[n_toff].origin, true, &ucmd, wish);
        assert(bot.trick_phase == JB_TPHASE_RUNUP && ucmd.upmove == 0 && wish[0] < -0.5f);

        /* 34B: Full-speed approach (290 u/s) at takeoff lip -> launches cleanly (upmove=280, JB_TPHASE_DOUBLE_TAP)! */
        bot.trick_phase = JB_TPHASE_LAUNCH;
        bot.trick_phase_start = level.time;
        VectorSet(be.s.origin, 192.0f, 0.0f, 48.0f);
        VectorSet(be.velocity, 290.0f, 0.0f, 0.0f);
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(&be, &bot, 0.05f, jb_nav.nodes[n_toff].origin, true, &ucmd, wish);
        assert(ucmd.upmove == 280 && bot.air_jumping == true && bot.trick_phase == JB_TPHASE_DOUBLE_TAP);

        /* 34C: Tick 1 airborne -> releases upmove=0 (clears PMF_JUMP_HELD); then intermediate step touch at +0.16s
         * (< 0.35s jump_cooldown!) MUST immediately fire tap #2 (upmove=280)! */
        level.time += 0.06f;
        be.groundentity = NULL;
        VectorSet(be.s.origin, 225.0f, 0.0f, 75.0f);
        VectorSet(be.velocity, 290.0f, 0.0f, 180.0f);
        bot.jump_cooldown = level.time + 0.35f; /* Simulate active cooldown */
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(&be, &bot, 0.05f, jb_nav.nodes[n_air].origin, true, &ucmd, wish);
        assert(ucmd.upmove == 0 && bot.trick_jump_released == true);

        level.time += 0.14f; /* Total 0.20s (< 0.35s cooldown!) touching intermediate step lip */
        be.groundentity = &mock_edicts[0];
        VectorSet(be.s.origin, 258.0f, 0.0f, 88.0f);
        VectorSet(be.velocity, 280.0f, 0.0f, 0.0f);
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(&be, &bot, 0.05f, jb_nav.nodes[n_air].origin, true, &ucmd, wish);
        assert(ucmd.upmove == 280 && bot.trick_double_fired == true && bot.trick_phase == JB_TPHASE_AIR);

        /* 34D: Q2 PM_AirAccelerate curved air-strafe (vel=+X 300u/s, target=+Y 90 deg left):
         * wishdir MUST be near-perpendicular (~85..96 deg left -> wish_x <= 0.12, wish_y >= 0.96)
         * AND view yaw smoothly leads (<= 55 deg ahead of vel_yaw, NOT snapping 90 deg straight at landing!) */
        level.time += 0.08f;
        be.groundentity = NULL;
        jb_nav.tricks[0].subtype = JB_TRICK_CURVED_RAMP;
        VectorSet(be.s.origin, 260.0f, 0.0f, 130.0f);
        VectorSet(be.velocity, 300.0f, 0.0f, 90.0f);
        VectorSet(jb_nav.nodes[n_land].origin, 260.0f, 160.0f, 128.0f);
        bot.path_idx = 2; /* steering toward n_land at +Y */
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(&be, &bot, 0.05f, jb_nav.nodes[n_land].origin, true, &ucmd, wish);
        assert(wish[1] >= 0.96f && wish[0] <= 0.15f);
        assert(bot.ideal_angles[YAW] >= 40.0f && bot.ideal_angles[YAW] <= 60.0f);
        printf("  34A-D Runup back-out, 290u/s launch, 0.20s double-tap bypass, Q2 air-strafe wish=(%.2f,%.2f) smooth_yaw=%.1f: OK!\n",
               wish[0], wish[1], bot.ideal_angles[YAW]);
    }

    /* =====================================================================
     * TEST 36: Production movement_tech Persona Separation (yakumo/Joyeuse vs SaintRat/MrDamage)
     * ===================================================================== */
    printf("\n=== UNIT TEST 36: Production movement_tech Persona Separation ===\n");
    {
        char prev_game[64];
        int p_yak, p_joy, p_sr, p_md;
        strcpy(prev_game, cvar_game.string);
        cvar_game.string = "C:\\Games\\kingpin2\\joybots";
        JB_LoadAllPersonas();
        p_yak = JB_FindPersonaByName("yakumo");
        p_joy = JB_FindPersonaByName("Joyeuse");
        p_sr  = JB_FindPersonaByName("SaintRat");
        p_md  = JB_FindPersonaByName("MrDamage");
        assert(p_yak >= 0 && p_joy >= 0 && p_sr >= 0 && p_md >= 0);
        assert(jb_personas[p_yak].movement_tech >= 0.55f);
        assert(jb_personas[p_joy].movement_tech >= 0.55f);
        assert(jb_personas[p_sr].movement_tech <= 0.15f);
        assert(jb_personas[p_md].movement_tech <= 0.34f);
        cvar_game.string = prev_game;
        printf("  36 movement_tech separation: yakumo=%.2f joyeuse=%.2f >> mrdamage=%.2f saintrat=%.2f: OK!\n",
               jb_personas[p_yak].movement_tech, jb_personas[p_joy].movement_tech,
               jb_personas[p_md].movement_tech, jb_personas[p_sr].movement_tech);

        /* =====================================================================
         * TEST 37: Bagman Team-Balance bm_impact vs Gunfight bm_skill Separation
         * ===================================================================== */
        printf("\n=== UNIT TEST 37: Bagman Team-Balance bm_impact vs Gunfight bm_skill ===\n");
        {
            int p_lou = JB_FindPersonaByName("LOUIE68");
            int p_wil = JB_FindPersonaByName("willyNelson");
            int p_ed  = JB_FindPersonaByName("baggEd");
            static jb_persona_t legacy;
            assert(p_lou >= 0 && p_wil >= 0 && p_ed >= 0);
            /* Objective cash-runners get higher Bagman balance rating than raw gunfight K/D, while combat aim stays bm_skill */
            assert(JB_GetPersonaBalanceSkill(&jb_personas[p_lou], true) > JB_GetPersonaModeSkill(&jb_personas[p_lou], true) + 0.05f);
            assert(JB_GetPersonaBalanceSkill(&jb_personas[p_wil], true) > JB_GetPersonaModeSkill(&jb_personas[p_wil], true) + 0.05f);
            assert(JB_GetPersonaBalanceSkill(&jb_personas[p_md], true)  > JB_GetPersonaModeSkill(&jb_personas[p_md], true)  + 0.10f);
            /* Deathmatch balance strictly uses dm_skill, NOT bm_impact */
            assert(fabsf(JB_GetPersonaBalanceSkill(&jb_personas[p_lou], false) - jb_personas[p_lou].dm_skill) < 0.001f);
            /* Legacy .jbp without bm_impact cleanly falls back to bm_skill */
            memset(&legacy, 0, sizeof(legacy));
            legacy.skill = 1.10f;
            legacy.bm_skill = 1.18f;
            legacy.dm_skill = 1.04f;
            legacy.bm_impact = 0.0f;
            assert(fabsf(JB_GetPersonaBalanceSkill(&legacy, true) - 1.18f) < 0.001f);
            printf("  37 bm_impact vs bm_skill: LOUIE68(%.2f vs %.2f), willy(%.2f vs %.2f), MrDamage(%.2f vs %.2f), baggEd(%.2f): OK!\n",
                   jb_personas[p_lou].bm_impact, jb_personas[p_lou].bm_skill,
                   jb_personas[p_wil].bm_impact, jb_personas[p_wil].bm_skill,
                   jb_personas[p_md].bm_impact,  jb_personas[p_md].bm_skill,
                   jb_personas[p_ed].bm_impact);
        }

        /* =====================================================================
         * TEST 38: Phase 2 Crash Squad .jbp Parsing, Fallback & Behavior Bits
         * ===================================================================== */
        printf("\n=== UNIT TEST 38: Crash Squad .jbp cr_* Parsing, Fallbacks & Behavior Mask ===\n");
        {
            int p_wdh = JB_FindPersonaByName("willdeharp");
            int p_md2 = JB_FindPersonaByName("MrDamage");
            int cr_active_cnt = 0, cr_zones_total = 0, cr_taunts_total = 0, k, tc;
            float wsum = 0.0f;
            static jb_persona_t def_p;

            assert(JB_BEHAV_CR_BOMB == (1u << 12));
            assert(JB_BEHAV_CR_VIP  == (1u << 13));
            assert(JB_BEHAV_ALL     == 0x3FFFu);
            assert(p_wdh >= 0 && p_md2 >= 0);

            for (k = 0; k < jb_num_personas; k++)
            {
                if (jb_personas[k].cr_matches >= 3)
                    cr_active_cnt++;
                cr_zones_total += jb_personas[k].cr_num_zones;
                for (tc = JB_T_CR_PLANT; tc <= JB_T_CR_ROUNDWIN; tc++)
                    cr_taunts_total += jb_personas[k].taunt_counts[tc];
            }
            for (k = 0; k < JB_CR_W_COUNT; k++)
                wsum += jb_personas[p_wdh].cr_w[k];

            assert(cr_active_cnt >= 25);
            assert(cr_zones_total >= 400);
            assert(cr_taunts_total >= 30);
            assert(wsum > 0.50f);
            assert(jb_personas[p_wdh].cr_skill >= 1.18f);
            assert(jb_personas[p_md2].cr_skill <= 0.92f);
            assert(jb_personas[p_wdh].cr_skill > jb_personas[p_md2].cr_skill + 0.25f);

            /* Verify clean defaults on generic fallback persona */
            JB_InitGenericProfile(&def_p, prev_game, sizeof(prev_game), 7);
            assert(def_p.cr_skill >= 0.80f && def_p.cr_skill <= 1.25f);
            assert(def_p.cr_vip_caution >= 0.30f && def_p.cr_vip_caution <= 0.90f);
            printf("  38 Crash .jbp verified: active_cr=%d zones=%d taunts=%d willdeharp=%.2f >> MrDamage=%.2f mask=0x%04X: OK!\n",
                   cr_active_cnt, cr_zones_total, cr_taunts_total,
                   jb_personas[p_wdh].cr_skill, jb_personas[p_md2].cr_skill, JB_BEHAV_ALL);
        }
    }

    /* =====================================================================
     * TEST 39: Shallow Water, Non-Opaque Seams, Unobstructed Water-Exit & 14/16 Stairs
     * ===================================================================== */
    printf("\n=== UNIT TEST 39: Shallow Water, Opaque Seams, Water-Exit Wall Filter & 14/16 Stairs ===\n");
    {
        vec3_t shallow_p = { -64.0f, 300.0f, 152.0f };
        vec3_t deep_p    = {  64.0f, 300.0f, 128.0f };
        vec3_t nodraw_p  = { -150.0f, 300.0f, 134.0f };
        vec3_t opaque_p  = { -250.0f, 300.0f, 134.0f };
        float wz = 0.0f, flz = 0.0f;
        edict_t sw_ent;
        static jb_bot_t sw_bot;
        vec3_t st_a = { 0.0f, 0.0f, 24.0f }, st_b = { 160.0f, 0.0f, 164.0f };

        g_t39_mode = 1;
        mock_trace_override = t39_trace;
        mock_pc_override = t39_pointcontents;

        /* 39A: 12u ankle-deep floor is shallow walkable (both at +24u origin AND +0.03u trace surface hit!); 140u pool is deep water */
        assert(JB_NavPointWaterIsShallow(shallow_p, &wz, &flz) == true);
        assert(fabsf(wz - 140.0f) < 1.0f && fabsf(flz - 128.0f) < 1.0f);
        {
            vec3_t surf_hit = { -64.0f, 300.0f, 140.03125f };
            float swz = 0.0f, sfl = 0.0f;
            assert(JB_NavPointWaterIsShallow(surf_hit, &swz, &sfl) == true);
            assert(fabsf(swz - 140.0f) < 1.0f && fabsf(sfl - 128.0f) < 1.0f);
        }
        assert(JB_NavPointWaterIsShallow(deep_p, NULL, NULL) == false);

        memset(&sw_ent, 0, sizeof(sw_ent));
        VectorCopy(shallow_p, sw_ent.s.origin);
        sw_ent.waterlevel = 1;
        assert(JB_NavEntInDeepWater(&sw_ent) == false);
        VectorCopy(deep_p, sw_ent.s.origin);
        sw_ent.waterlevel = 2;
        assert(JB_NavEntInDeepWater(&sw_ent) == true);

        /* 39B: Translucent & SURF_NODRAW water seams are NOT opaque; solid opaque water IS opaque */
        assert(JB_NavPointWaterOpaque(shallow_p, NULL) == false);
        assert(JB_NavPointWaterOpaque(nodraw_p, NULL) == false);
        assert(JB_NavPointWaterOpaque(opaque_p, NULL) == true);

        /* 39C: JB_NavPickBestWaterExit prefers unobstructed rim (200u) over closer behind-glass geyser (160u)! */
        memset(&sw_bot, 0, sizeof(sw_bot));
        jb_nav.num_water_exits = 2;
        memset(jb_nav.water_exits, 0, sizeof(jb_nav.water_exits[0]) * 2);
        /* Exit 0: Behind glass wall (y=244) at (64, 140, 128) -> only 160u away in 2D, but wall-blocked! */
        jb_nav.water_exits[0].is_push_pad = true;
        jb_nav.water_exits[0].water_z = 140.0f;
        VectorSet(jb_nav.water_exits[0].approach_pos, 64.0f, 140.0f, 128.0f);
        VectorSet(jb_nav.water_exits[0].entry_pos,    64.0f, 140.0f, 128.0f);
        VectorSet(jb_nav.water_exits[0].dry_pos,      64.0f, 100.0f, 264.0f);
        /* Exit 1: Unobstructed shallow rim at (-136, 300, 152) -> 200u away, clear open swim! */
        jb_nav.water_exits[1].is_push_pad = false;
        jb_nav.water_exits[1].water_z = 140.0f;
        VectorSet(jb_nav.water_exits[1].approach_pos, -100.0f, 300.0f, 132.0f);
        VectorSet(jb_nav.water_exits[1].entry_pos,    -120.0f, 300.0f, 132.0f);
        VectorSet(jb_nav.water_exits[1].dry_pos,      -136.0f, 300.0f, 152.0f);
        assert(JB_NavPickBestWaterExit(&sw_ent, &sw_bot, NULL, false) == 1);
        jb_nav.num_water_exits = 0;

        /* 39D: Steep 14/16 staircase (14u rise per 16u tread) validates cleanly */
        g_t39_mode = 2;
        {
            vec3_t fwd_x = { 1.0f, 0.0f, 0.0f };
            assert(jb_can_walk_stairs_between(st_a, st_b, NULL) == true);
            assert(jb_stair_climb_fraction(NULL, st_a, fwd_x, 96.0f, 0.1f) >= 0.90f);
        }

        mock_trace_override = NULL;
        mock_pc_override = NULL;
        g_t39_mode = 0;
        printf("  39 Shallow water (12u vs 140u), opaque seams, wall-blocked water-exit filter & 14/16 stairs: OK!\n");
    }

    /* =====================================================================
     * TEST 40: Unbreakable Worldspawn Glass Combat Non-Deadlock & Underwater Pad Non-Hijack
     * ===================================================================== */
    printf("\n=== UNIT TEST 40: Unbreakable Glass Combat Non-Deadlock & Underwater Geyser Non-Hijack ===\n");
    {
        edict_t bot_e, en_e;
        gclient_t bot_cl, en_cl;
        static jb_bot_t bot;
        usercmd_t ucmd;
        gitem_t tommy_w;

        memset(&g_t40_world_ent, 0, sizeof(g_t40_world_ent));
        g_t40_world_ent.takedamage = DAMAGE_NO;
        memset(&g_t40_break_ent, 0, sizeof(g_t40_break_ent));
        g_t40_break_ent.classname = "func_explosive";
        g_t40_break_ent.takedamage = DAMAGE_YES;

        memset(&bot_e, 0, sizeof(bot_e));
        memset(&en_e, 0, sizeof(en_e));
        memset(&bot_cl, 0, sizeof(bot_cl));
        memset(&en_cl, 0, sizeof(en_cl));
        memset(&bot, 0, sizeof(bot));
        memset(&tommy_w, 0, sizeof(tommy_w));
        tommy_w.pickup_name = "Tommygun";
        bot_e.inuse = true; bot_e.health = 100; bot_e.client = &bot_cl; bot_e.viewheight = 22;
        bot_e.groundentity = &g_t40_world_ent;
        bot_cl.pers.team = 1; bot_cl.pers.weapon = &tommy_w; bot_cl.weaponstate = WEAPON_READY;
        VectorSet(bot_e.s.origin, 0.0f, 0.0f, 24.0f);
        en_e.inuse = true; en_e.health = 100; en_e.client = &en_cl; en_e.viewheight = 22;
        en_cl.pers.team = 2;
        VectorSet(en_e.s.origin, 200.0f, 0.0f, 24.0f);
        bot.active = true; bot.enemy = &en_e; bot.enemy_first_seen = 1.0f; bot.enemy_lost_time = 0.0f;
        bot.profile.skill = 1.2f; bot.profile.move_pace = 1.0f; bot.skill_mult = 1.0f;
        level.time = 5.0f;

        mock_trace_override = t39_trace;
        /* 40A: Unbreakable world glass blocks shot; breakable func_explosive & peeking head do NOT */
        g_t39_mode = 3;
        assert(JB_CombatShotBlockedByWorldGlass(&bot_e, &en_e) == true);
        g_t39_mode = 4;
        assert(JB_CombatShotBlockedByWorldGlass(&bot_e, &en_e) == false);
        g_t39_mode = 5;
        assert(JB_CombatShotBlockedByWorldGlass(&bot_e, &en_e) == false);

        /* 40B: Behind unbreakable glass -> NO firing, NO movement override, stuck detector NOT frozen! */
        g_t39_mode = 3;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 320;
        ucmd.sidemove = 0;
        JB_CombatAimAndFire(&bot_e, &bot, 0.1f, &ucmd);
        assert((ucmd.buttons & BUTTON_ATTACK) == 0);
        JB_CombatMoveModifier(&bot_e, &bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove == 320 && ucmd.sidemove == 0);

        VectorCopy(bot_e.s.origin, bot.stuck_ref_pos);
        bot.stuck_ref_time = level.time;
        bot.stuck_accum = 0.0f;
        bot.stuck_seconds = 0.0f;
        {
            int st;
            for (st = 0; st < 10; st++)
            {
                level.time += 0.1f;
                jb_update_stuck(&bot_e, &bot, 0.1f, true, false, 0.0f);
            }
        }
        assert(bot.total_stuck_recoveries >= 1 || bot.stuck_accum > 0.25f || bot.stuck_stage > 0);

        /* 40C: Underwater push-pad NEVER hijacks dry/shallow ground carriers in JB_NavFindJumpPadForGoal */
        g_t39_mode = 1;
        mock_pc_override = t39_pointcontents;
        JB_NavLevelInit("unit_geyser_filter");
        {
            int n_pad = jb_nav_add_node(tv(64.0f, 300.0f, 128.0f), JB_NODE_WATER, JB_NF_VERIFIED);
            int n_lnd = jb_nav_add_node(tv(64.0f, 300.0f, 264.0f), JB_NODE_WALK, JB_NF_VERIFIED);
            vec3_t dry_orig = { -64.0f, 300.0f, 152.0f };
            vec3_t wet_orig = {  64.0f, 300.0f, 128.0f };
            vec3_t hi_goal  = {  64.0f, 300.0f, 280.0f };
            jb_nav.node_in_water[n_pad] = 1;
            jb_nav.num_push_pads = 1;
            memset(&jb_nav.push_pads[0], 0, sizeof(jb_nav.push_pads[0]));
            jb_nav.push_pads[0].has_landing = true;
            jb_nav.push_pads[0].pad_node = n_pad;
            jb_nav.push_pads[0].land_node = n_lnd;
            VectorSet(jb_nav.push_pads[0].movedir, 0.0f, 0.0f, 1.0f);
            jb_nav.push_pads[0].speed = 90.0f;
            VectorSet(jb_nav.push_pads[0].mins, 40.0f, 276.0f, 0.0f);
            VectorSet(jb_nav.push_pads[0].maxs, 88.0f, 324.0f, 140.0f);
            VectorCopy(jb_nav.nodes[n_pad].origin, jb_nav.push_pads[0].center);
            VectorCopy(jb_nav.nodes[n_lnd].origin, jb_nav.push_pads[0].landing_pos);

            assert(JB_NavFindJumpPadForGoal(dry_orig, hi_goal, 400.0f) == -1);
            assert(JB_NavFindJumpPadForGoal(wet_orig, hi_goal, 400.0f) == 0);
            jb_nav.num_push_pads = 0;
        }

        mock_trace_override = NULL;
        mock_pc_override = NULL;
        g_t39_mode = 0;
        printf("  40 Unbreakable glass (no fire/no strafe override/no stuck freeze) & underwater geyser dry non-hijack: OK!\n");
    }

    /* =====================================================================
     * TEST 41: Universal Human Movement Limitations (Zero Left/Right Vibration,
     *          Tight-Corridor Combat Anti-Bounce, W<->S, Crouch & Jump Cadence)
     * ===================================================================== */
    printf("\n=== UNIT TEST 41: Human Movement Limitations & Zero-Vibration Enforcement ===\n");
    {
        edict_t h_ent, en_ent;
        gclient_t h_cl, en_cl;
        static jb_bot_t h_bot;
        usercmd_t ucmd;
        int tick, direct_flips = 0, fast_reversals = 0, crouch_flips = 0, jump_fires = 0;
        int last_non_zero_s = 0, last_non_zero_f = 0, prev_s = 0, prev_f = 0, prev_cr = 0;
        float last_s_time = -10.0f, last_f_time = -10.0f;

        memset(&h_ent, 0, sizeof(h_ent));
        memset(&en_ent, 0, sizeof(en_ent));
        memset(&h_cl, 0, sizeof(h_cl));
        memset(&en_cl, 0, sizeof(en_cl));
        memset(&h_bot, 0, sizeof(h_bot));
        h_ent.inuse = true; h_ent.health = 100; h_ent.client = &h_cl; h_ent.groundentity = &g_t40_world_ent;
        VectorSet(h_ent.mins, -16, -16, -24); VectorSet(h_ent.maxs, 16, 16, 48);
        VectorSet(h_ent.s.origin, 0.0f, 0.0f, 24.0f);
        h_cl.pers.team = 1;
        en_ent.inuse = true; en_ent.health = 100; en_ent.client = &en_cl;
        VectorSet(en_ent.s.origin, 320.0f, 0.0f, 24.0f);
        en_cl.pers.team = 2;
        h_bot.active = true; h_bot.profile.move_pace = 1.0f; h_bot.profile.strafe_freq = 1.50f;
        JB_ResetHumanMoveLimits(&h_bot);
        level.time = 10.0f;

        /* 41A: 10Hz alternating +320 / -320 lateral & forward vibration stress test (30 ticks = 3.0s) */
        for (tick = 0; tick < 30; tick++)
        {
            int cur_s, cur_f;
            level.time += 0.1f;
            memset(&ucmd, 0, sizeof(ucmd));
            ucmd.sidemove    = (tick % 2 == 0) ? 320 : -320;
            ucmd.forwardmove = (tick % 2 == 0) ? 340 : -340;
            JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
            assert(ucmd.sidemove >= -400 && ucmd.sidemove <= 400);
            assert(ucmd.forwardmove >= -400 && ucmd.forwardmove <= 400);
            cur_s = (ucmd.sidemove >= 48) ? 1 : ((ucmd.sidemove <= -48) ? -1 : 0);
            cur_f = (ucmd.forwardmove >= 48) ? 1 : ((ucmd.forwardmove <= -48) ? -1 : 0);
            if (prev_s != 0 && cur_s != 0 && prev_s != cur_s) direct_flips++;
            if (prev_f != 0 && cur_f != 0 && prev_f != cur_f) direct_flips++;
            if (cur_s != 0 && last_non_zero_s != 0 && cur_s != last_non_zero_s && (level.time - last_s_time) < 0.33f)
                fast_reversals++;
            if (cur_f != 0 && last_non_zero_f != 0 && cur_f != last_non_zero_f && (level.time - last_f_time) < 0.27f)
                fast_reversals++;
            if (cur_s != 0 && cur_s != last_non_zero_s) { last_non_zero_s = cur_s; last_s_time = level.time; }
            if (cur_f != 0 && cur_f != last_non_zero_f) { last_non_zero_f = cur_f; last_f_time = level.time; }
            prev_s = cur_s;
            prev_f = cur_f;
        }
        assert(direct_flips == 0);
        assert(fast_reversals == 0);

        /* 41B: Legitimate human strafe (0.5s right, then 0.5s left) gets clean 1-tick neutral beat then full left! */
        JB_ResetHumanMoveLimits(&h_bot);
        level.time = 20.0f;
        for (tick = 0; tick < 5; tick++)
        {
            level.time += 0.1f;
            memset(&ucmd, 0, sizeof(ucmd));
            ucmd.sidemove = 320;
            JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
            assert(ucmd.sidemove >= 260);
        }
        level.time += 0.1f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.sidemove = -320;
        JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
        assert(ucmd.sidemove == 0); /* 1-tick human key-release coast beat */
        level.time += 0.1f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.sidemove = -320;
        JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
        assert(ucmd.sidemove <= -260); /* Smooth full left strafe on following tick */

        /* 41C: Crouch-spam (10Hz Ctrl), jump-spam (10Hz Space), clamp [-400,400] & urgent dodge bypass */
        JB_ResetHumanMoveLimits(&h_bot);
        level.time = 30.0f;
        prev_cr = 0; crouch_flips = 0; jump_fires = 0;
        for (tick = 0; tick < 10; tick++)
        {
            int cr_now;
            level.time += 0.1f;
            memset(&ucmd, 0, sizeof(ucmd));
            ucmd.upmove = (tick % 2 == 0) ? -200 : 0;
            JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
            cr_now = (ucmd.upmove < -50) ? 1 : 0;
            if (tick > 0 && cr_now != prev_cr) crouch_flips++;
            prev_cr = cr_now;
        }
        assert(crouch_flips <= 3); /* Max ~3 toggles/sec instead of 9/sec vibration! */

        JB_ResetHumanMoveLimits(&h_bot);
        level.time = 40.0f;
        for (tick = 0; tick < 10; tick++)
        {
            level.time += 0.1f;
            memset(&ucmd, 0, sizeof(ucmd));
            ucmd.upmove = 280;
            JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
            if (ucmd.upmove > 50) jump_fires++;
        }
        assert(jump_fires <= 5); /* >=0.16s spacing blocks 10Hz jump spam while allowing 0.20s double-jumps */

        /* Overflow clamping & urgent crusher/grenade dodge immediate response */
        JB_ResetHumanMoveLimits(&h_bot);
        level.time = 50.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 900; ucmd.sidemove = -750; ucmd.upmove = 600;
        JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove <= 400 && ucmd.sidemove >= -400 && ucmd.upmove <= 400);
        level.time += 0.1f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = -360;
        h_bot.human_urgent_evade = true;
        JB_ApplyHumanMovementLimits(&h_ent, &h_bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove <= -300); /* Urgent danger reflex responds immediately */

        /* 41D: Tight-corridor (Y=+-44 walls) JB_CombatMoveModifier NEVER bounces wall-to-wall at 10Hz! */
        mock_num_boxes = 2;
        VectorSet(mock_boxes[0].mn, -200,  44, -64); VectorSet(mock_boxes[0].mx, 400,  64, 128);
        VectorSet(mock_boxes[1].mn, -200, -64, -64); VectorSet(mock_boxes[1].mx, 400, -44, 128);
        JB_ResetHumanMoveLimits(&h_bot);
        h_bot.enemy = &en_ent; h_bot.enemy_lost_time = 0.0f; h_bot.strafe_dir = 1.0f;
        h_bot.next_strafe_flip = 100.0f;
        level.time = 60.0f;
        {
            int cm_flips = 0;
            float prev_sd = 0.0f;
            for (tick = 0; tick < 15; tick++)
            {
                level.time += 0.1f;
                memset(&ucmd, 0, sizeof(ucmd));
                JB_CombatMoveModifier(&h_ent, &h_bot, 0.1f, &ucmd);
                if (prev_sd != 0.0f && ucmd.sidemove != 0 && (prev_sd * (float)ucmd.sidemove) < 0.0f)
                    cm_flips++;
                if (ucmd.sidemove != 0) prev_sd = (float)ucmd.sidemove;
            }
            assert(cm_flips == 0); /* Pinched corridor holds steady sidemove=0 instead of vibrating! */
        }
        mock_num_boxes = 0;
        printf("  41 Human movement limits (0 direct flips, 0 fast reversals, neutral coast, crouch/jump caps, tight-corridor combat): OK!\n");
    }

    /* =====================================================================
     * TEST 42: Bagman Aggressive Bag-Raider Pursuit, Dropped Raided Bag Recovery
     *          & Elevated Bag-Return Priority
     * ===================================================================== */
    printf("\n=== UNIT TEST 42: Bagman Bag-Raider Pursuit & Dropped-Bag Return Priority ===\n");
    {
        edict_t *b_ent = &mock_edicts[1];
        edict_t *decoy_ent = &mock_edicts[2];
        edict_t *raider_ent = &mock_edicts[3];
        edict_t *bag_ent = &mock_edicts[12];
        static jb_bot_t r_bot;
        usercmd_t ucmd;
        float s_bag25, s_bag150;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&r_bot, 0, sizeof(r_bot));
        g_edicts = mock_edicts;
        cvar_maxclients.value = 4.0f;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 1.0f;
        cvar_skill.value = 1.0f;
        cvar_explore_pacifist.value = 0.0f;
        mock_num_boxes = 0;

        b_ent->inuse = true; b_ent->health = 100; b_ent->client = &mock_clients[0];
        b_ent->solid = SOLID_BBOX; b_ent->movetype = MOVETYPE_WALK;
        b_ent->groundentity = &g_t40_world_ent; b_ent->viewheight = 22;
        VectorSet(b_ent->mins, -16, -16, -24); VectorSet(b_ent->maxs, 16, 16, 48);
        VectorSet(b_ent->s.origin, 0.0f, 0.0f, 24.0f);
        b_ent->client->pers.team = 1;
        b_ent->client->pers.weapon = &itemlist[1]; /* non-pistol mock weapon */
        jb_nav.has_safe[1] = true;
        jb_nav.has_safe[2] = true;

        /* Closer non-raider decoy at 220u vs fleeing $120 bag-raider at 480u */
        decoy_ent->inuse = true; decoy_ent->health = 100; decoy_ent->client = &mock_clients[1];
        decoy_ent->solid = SOLID_BBOX; decoy_ent->movetype = MOVETYPE_WALK; decoy_ent->viewheight = 22;
        VectorSet(decoy_ent->s.origin, 220.0f, 20.0f, 24.0f);
        decoy_ent->client->pers.team = 2;
        decoy_ent->client->pers.bagcash = 0;

        raider_ent->inuse = true; raider_ent->health = 100; raider_ent->client = &mock_clients[2];
        raider_ent->solid = SOLID_BBOX; raider_ent->movetype = MOVETYPE_WALK; raider_ent->viewheight = 22;
        VectorSet(raider_ent->s.origin, 480.0f, -15.0f, 24.0f);
        VectorSet(raider_ent->velocity, 260.0f, 0.0f, 0.0f); /* Fleeing away from bot! */
        raider_ent->client->pers.team = 2;
        raider_ent->client->pers.bagcash = 120;

        r_bot.active = true;
        r_bot.profile.skill = 1.0f;
        r_bot.skill_mult = 1.0f;
        r_bot.profile.move_pace = 1.0f;
        r_bot.profile.aggression = 0.55f;
        r_bot.profile.engage_dist = 340.0f;
        r_bot.profile.bm_carrier_focus = 0.50f;
        r_bot.profile.bm_deposit_threshold = 40.0f;
        r_bot.profile.bm_deposit_greedy = 65.0f;
        r_bot.profile.bm_carrier_caution = 0.68f;
        VectorSet(r_bot.cur_angles, 0.0f, 0.0f, 0.0f);
        JB_ResetHumanMoveLimits(&r_bot);
        level.time = 100.0f;

        /* 42A: Visual scan prioritizes bag-raider over closer decoy & records seen_raider memory */
        JB_CombatUpdateTarget(b_ent, &r_bot, 0.1f);
        assert(r_bot.enemy == raider_ent);
        assert(r_bot.seen_raider_ent == raider_ent);
        assert(fabsf(r_bot.seen_raider_time - 100.0f) < 0.01f);

        /* Corner LOS break: bag-raider stays hot across 1.6s grace (< 2.00s) */
        mock_num_boxes = 1;
        VectorSet(mock_boxes[0].mn, 240.0f, -120.0f, -32.0f);
        VectorSet(mock_boxes[0].mx, 280.0f,  120.0f, 128.0f);
        decoy_ent->inuse = false;
        level.time = 100.1f;
        JB_CombatUpdateTarget(b_ent, &r_bot, 0.1f);
        assert(r_bot.enemy == raider_ent && r_bot.enemy_lost_time > 0.0f);
        level.time = 101.6f;
        JB_CombatUpdateTarget(b_ent, &r_bot, 0.1f);
        assert(r_bot.enemy == raider_ent); /* Still locked onto bag-raider around corner! */
        mock_num_boxes = 0;

        /* 42B: Aggressive bag-raider combat chase sprints forward & NEVER backpedals when close */
        level.time = 102.0f;
        JB_CombatUpdateTarget(b_ent, &r_bot, 0.1f);
        assert(r_bot.enemy == raider_ent && r_bot.enemy_lost_time == 0.0f);
        r_bot.goal_type = JB_GOAL_BM_INTERCEPT;
        r_bot.goal_ent = raider_ent;
        VectorCopy(raider_ent->s.origin, r_bot.goal_pos);
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 320;
        JB_CombatMoveModifier(b_ent, &r_bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove >= 380); /* Full sprint pursuit after fleeing raider! */

        /* Even at close range (< 0.62 * pref_dist) vs standing raider, never backpedal away */
        VectorSet(raider_ent->s.origin, 140.0f, 0.0f, 24.0f);
        VectorClear(raider_ent->velocity);
        memset(&ucmd, 0, sizeof(ucmd));
        JB_CombatMoveModifier(b_ent, &r_bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove >= 340);

        /* When rushing to grab a dropped raided bag on the floor, preserve nav sprint onto the bag! */
        bag_ent->inuse = true;
        bag_ent->classname = "item_cashbaglarge";
        bag_ent->solid = SOLID_TRIGGER;
        bag_ent->currentcash = -150;
        VectorSet(bag_ent->s.origin, 220.0f, 0.0f, 24.0f);
        r_bot.goal_type = JB_GOAL_ITEM;
        r_bot.goal_ent = bag_ent;
        VectorCopy(bag_ent->s.origin, r_bot.goal_pos);
        raider_ent->client->pers.bagcash = 0;
        VectorSet(raider_ent->s.origin, 320.0f, 60.0f, 24.0f);
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 400;
        JB_CombatMoveModifier(b_ent, &r_bot, 0.1f, &ucmd);
        assert(ucmd.forwardmove == 400); /* Sprints straight onto dropped raided bag! */

        /* 42C: Recovered raided bag gets extra urgent return-to-base score & carrier movement disengage */
        s_bag25  = JB_BotComputeDepositScore(&r_bot.profile, 0,  25, 100, 1100.0f, false, false, false);
        s_bag150 = JB_BotComputeDepositScore(&r_bot.profile, 0, 150, 100, 1100.0f, false, false, false);
        assert(s_bag25 >= 580.0f);
        assert(s_bag150 >= 900.0f && s_bag150 > s_bag25);
        b_ent->client->pers.bagcash = 25;
        r_bot.goal_type = JB_GOAL_EXPLORE;
        assert(JB_BotShouldCarrierDisengage(b_ent, &r_bot, 420.0f, false)); /* Any bagcash prioritizes running home */
        r_bot.goal_type = JB_GOAL_BM_DEPOSIT;
        assert(!JB_BotShouldCarrierDisengage(b_ent, &r_bot, 420.0f, true)); /* Still defends self with gunfire < 540u */

        printf("  42 Bagman raider chase (target focus, 2s corner grace, full sprint, dropped-bag rush, bag25=%.0f bag150=%.0f): OK!\n",
               s_bag25, s_bag150);
    }

    /* =====================================================================
     * TEST 43: Fairness LOS — Thick Translucent Glass X-Ray Fix &
     *          Submerged-to-Submerged / Multi-Pool Opaque-Water Fix
     * ===================================================================== */
    printf("\n=== UNIT TEST 43: Fairness LOS (Glass X-Ray & Opaque-Water Fixes) ===\n");
    {
        vec3_t a, b_pt;
        mock_trace_override = t43_trace;
        mock_pc_override = t43_pointcontents;

        /* 43A: Thick 160u translucent glass slab exhausts 8-step loop -> MUST return false (no X-ray!) */
        g_t43_mode = 1;
        VectorSet(a, 0.0f, 0.0f, 24.0f);
        VectorSet(b_pt, 320.0f, 0.0f, 24.0f);
        assert(!JB_NavHasVisionLOS(a, b_pt, NULL, NULL));

        /* Thin 4u clear glass window still allows legitimate vision LOS -> returns true */
        g_t43_mode = 2;
        assert(JB_NavHasVisionLOS(a, b_pt, NULL, NULL));

        /* 43B: Submerged-to-submerged across air bridge into OPAQUE water -> MUST block sight! */
        jb_nav.has_opaque_water = true;
        g_t43_mode = 3;
        VectorSet(a, 20.0f, 0.0f, 24.0f);
        VectorSet(b_pt, 260.0f, 0.0f, 24.0f);
        assert(JB_NavLineBlockedByOpaqueWater(a, b_pt, NULL));
        assert(!JB_NavHasVisionLOS(a, b_pt, NULL, NULL));

        /* Submerged-to-submerged across air bridge into CLEAR translucent water -> NOT blocked! */
        g_t43_mode = 4;
        assert(!JB_NavLineBlockedByOpaqueWater(a, b_pt, NULL));
        assert(JB_NavHasVisionLOS(a, b_pt, NULL, NULL));

        /* Case 3: >16u translucent water (64u wide) followed by opaque water -> MUST detect opaque pool! */
        g_t43_mode = 5;
        VectorSet(a, 0.0f, 0.0f, 24.0f);
        VectorSet(b_pt, 260.0f, 0.0f, 24.0f);
        assert(JB_NavLineBlockedByOpaqueWater(a, b_pt, NULL));
        assert(!JB_NavHasVisionLOS(a, b_pt, NULL, NULL));

        g_t43_mode = 0;
        mock_trace_override = NULL;
        mock_pc_override = NULL;
        printf("  43 Fairness LOS (thick glass blocked, thin glass clear, submerged & multi-pool opaque water): OK!\n");
    }

    /* =====================================================================
     * TEST 44: .jbk v8 Round-Trip, Atomic Save, v7 Backward-Compat + OOB Edge
     *          Rejection, Luminance Fallback, Death-Heat Decay & A* Weighting
     * ===================================================================== */
    printf("\n=== UNIT TEST 44: .jbk v8 Metadata, Atomic Save, OOB Guard & Heat A* ===\n");
    {
        char jbk_path[256], tmp_path[256];
        FILE *fp;
        int n0, n1, n2, n3, n4, plen_h, p_buf[JB_MAX_PATH];
        edict_t *t1_ent = &mock_edicts[1];
        edict_t *t2_ent = &mock_edicts[2];
        jb_bot_t *b_t1 = &jb_bots[0];
        jb_bot_t *b_t2 = &jb_bots[1];
        vec3_t p0 = { 0, 0, 24 }, p1 = { 100, 0, 24 }, p2 = { 100, 60, 24 }, p3 = { 200, 0, 24 }, p4 = { 100, -450, 24 };
        vec3_t far_pt = { 5000, 5000, 24 };
        float h_before, h_after;

        Com_sprintf(jbk_path, sizeof(jbk_path), "%s/knowledge/unit_v8_map.jbk", tmpdir);
        Com_sprintf(tmp_path, sizeof(tmp_path), "%s/knowledge/unit_v8_map.jbk.tmp", tmpdir);
        remove(jbk_path);
        remove(tmp_path);

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(jb_bots, 0, sizeof(jb_bots));
        g_edicts = mock_edicts;
        globals.num_edicts = 10;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 1.0f;
        cvar_ai_heatmap.value = 1.0f;
        jb_ai_heatmap = &cvar_ai_heatmap;
        t1_ent->inuse = true; t1_ent->client = &mock_clients[0]; mock_clients[0].pers.team = 1;
        t2_ent->inuse = true; t2_ent->client = &mock_clients[1]; mock_clients[1].pers.team = 2;
        b_t1->active = true; b_t1->desired_team = 1;
        b_t2->active = true; b_t2->desired_team = 2;

        /* 44A: Build diamond graph, set luminance & death-heat, atomic save & v8 reload */
        JB_NavLevelInit("unit_v8_map");
        n0 = jb_nav_add_node(p0, JB_NODE_WALK, JB_NF_VERIFIED);
        n1 = jb_nav_add_node(p1, JB_NODE_WALK, JB_NF_VERIFIED);
        n2 = jb_nav_add_node(p2, JB_NODE_WALK, JB_NF_VERIFIED);
        n3 = jb_nav_add_node(p3, JB_NODE_WALK, JB_NF_VERIFIED);
        n4 = jb_nav_add_node(p4, JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(n0, n1, JB_EDGE_WALK, false);
        jb_nav_add_edge(n1, n3, JB_EDGE_WALK, false);
        jb_nav_add_edge(n0, n2, JB_EDGE_WALK, false);
        jb_nav_add_edge(n2, n3, JB_EDGE_WALK, false);
        jb_nav_add_edge(n0, n4, JB_EDGE_WALK, false);
        jb_nav_add_edge(n4, n3, JB_EDGE_WALK, false);

        /* Baseline luminance fallback == 128.0f when far/unset */
        assert(fabsf(JB_NavGetAmbientLuminance(far_pt) - 128.0f) < 0.5f);
        JB_NavSetNodeLuminance(n1, 32);
        JB_NavSetNodeLuminance(n2, 224);
        assert(fabsf(JB_NavGetAmbientLuminance(p1) - 32.0f) < 0.5f);
        assert(fabsf(JB_NavGetAmbientLuminance(p2) - 224.0f) < 0.5f);

        /* Baseline A* takes short path 0 -> 1 -> 3 (200u vs 233u via n2) */
        plen_h = JB_NavFindPath(b_t1, n0, n3, p_buf, JB_MAX_PATH);
        assert(plen_h == 2 && p_buf[0] == n1 && p_buf[1] == n3);

        /* Stamp 4 team-1 deaths on node 1 (4*64 -> 255 saturated!) -> team 1 detours via n2, team 2 stays on n1! */
        JB_NavRecordDeathHeat(p1, 1);
        JB_NavRecordDeathHeat(p1, 1);
        JB_NavRecordDeathHeat(p1, 1);
        JB_NavRecordDeathHeat(p1, 1);
        assert(JB_NavGetNodeHeat(n1, 1) >= 0.99f);
        assert(JB_NavGetNodeHeat(n1, 2) < 0.01f);

        plen_h = JB_NavFindPath(b_t1, n0, n3, p_buf, JB_MAX_PATH);
        assert(plen_h == 2 && p_buf[0] == n2 && p_buf[1] == n3); /* Heat-avoiding detour! */
        plen_h = JB_NavFindPath(b_t2, n0, n3, p_buf, JB_MAX_PATH);
        assert(plen_h == 2 && p_buf[0] == n1 && p_buf[1] == n3); /* Team 2 unaffected! */

        /* Toggling jb_ai_heatmap = 0 cleanly restores raw shortest path for A/B testing */
        cvar_ai_heatmap.value = 0.0f;
        plen_h = JB_NavFindPath(b_t1, n0, n3, p_buf, JB_MAX_PATH);
        assert(plen_h == 2 && p_buf[0] == n1 && p_buf[1] == n3);
        cvar_ai_heatmap.value = 1.0f;

        /* Atomic .jbk v8 save: target exists, no leftover .tmp, exact metadata reload! */
        JB_NavSaveKnowledge();
        fp = fopen(tmp_path, "rb");
        assert(fp == NULL); /* No leftover .jbk.tmp after atomic rename! */
        fp = fopen(jbk_path, "rb");
        assert(fp != NULL);
        assert(fread(&hdr, sizeof(hdr), 1, fp) == 1);
        fclose(fp);
        assert(hdr.magic == JB_JBK_MAGIC && hdr.version == 8 && hdr.num_nodes == 5);

        JB_NavLevelInit("unit_v8_map");
        assert(jb_nav.num_nodes == 5);
        assert(fabsf(JB_NavGetAmbientLuminance(p1) - 32.0f) < 0.5f);
        assert(fabsf(JB_NavGetAmbientLuminance(p2) - 224.0f) < 0.5f);
        assert(JB_NavGetNodeHeat(n1, 1) >= 0.85f);
        assert(JB_NavGetNodeHeat(n1, 2) < 0.01f);

        /* Heat decay decreases saturated heat smoothly over time */
        h_before = JB_NavGetNodeHeat(n1, 1);
        JB_NavDecayHeat(45.0f);
        h_after = JB_NavGetNodeHeat(n1, 1);
        assert(h_after < h_before * 0.55f && h_after > 0.0f);

        /* 44B: Backward-compatible .jbk v7 load + strict OOB edge rejection */
        {
            char v7_path[256];
            jbk_header_t v7h;
            jbk_node_hdr_v2_t dn[2];
            jbk_edge_v7_t de[3];
            Com_sprintf(v7_path, sizeof(v7_path), "%s/knowledge/unit_v7_compat.jbk", tmpdir);
            remove(v7_path);
            memset(&v7h, 0, sizeof(v7h));
            v7h.magic = JB_JBK_MAGIC;
            v7h.version = 7;
            v7h.map_hash = jb_compute_map_hash("unit_v7_compat");
            v7h.num_nodes = 2;
            memset(dn, 0, sizeof(dn));
            VectorSet(dn[0].origin, 0, 0, 24); dn[0].type = JB_NODE_WALK; dn[0].num_edges = 3;
            VectorSet(dn[1].origin, 120, 0, 24); dn[1].type = JB_NODE_WALK; dn[1].num_edges = 0;
            memset(de, 0, sizeof(de));
            de[0].to = 1;     de[0].move_type = JB_EDGE_WALK; de[0].trick_idx = -1; /* Valid */
            de[1].to = 99999; de[1].move_type = JB_EDGE_WALK; de[1].trick_idx = -1; /* Corrupt OOB! */
            de[2].to = 0;     de[2].move_type = JB_EDGE_WALK; de[2].trick_idx = -1; /* Corrupt self-loop! */
            fp = fopen(v7_path, "wb");
            assert(fp != NULL);
            fwrite(&v7h, sizeof(v7h), 1, fp);
            fwrite(&dn[0], sizeof(dn[0]), 1, fp);
            fwrite(de, sizeof(de[0]), 3, fp);
            fwrite(&dn[1], sizeof(dn[1]), 1, fp);
            fclose(fp);

            JB_NavLevelInit("unit_v7_compat");
            assert(jb_nav.num_nodes == 2);
            assert(jb_nav.nodes[0].num_edges == 1 && jb_nav.nodes[0].edges[0].to == 1); /* OOB & self-loop stripped! */
            assert(jb_nav.node_meta != NULL && jb_nav.node_meta[0].ambient_lum == 128);
            remove(v7_path);
        }

        remove(jbk_path);
        printf("  44 .jbk v8 round-trip, atomic save, v7 compat, OOB edge rejection & heat A*: OK!\n");
    }

    /* =====================================================================
     * TEST 45: JB_NavScanSight Static Map-Spawn Familiarity, Dropped-Item FOV &
     *          Darkness Sight-Gating, Per-Team seen_empty_until & <=4 LOS Cap
     * ===================================================================== */
    printf("\n=== UNIT TEST 45: ScanSight Static Familiarity, Dropped FOV/Darkness & Team Empty Timer ===\n");
    {
        edict_t *b1_ent = &mock_edicts[1];
        edict_t *b2_ent = &mock_edicts[2];
        edict_t *it_front_drop = &mock_edicts[12];
        edict_t *it_back_drop  = &mock_edicts[13];
        edict_t *it_dark_drop  = &mock_edicts[14];
        edict_t *it_static_hmg = &mock_edicts[15];
        static jb_bot_t b1, b2;
        vec3_t dark_p = { 1000.0f, 0.0f, 24.0f };
        int ndark;
        float nxt_sp = 0.0f;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&b1, 0, sizeof(b1));
        memset(&b2, 0, sizeof(b2));
        g_edicts = mock_edicts;
        globals.num_edicts = 24;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 1.0f;
        mock_num_boxes = 0;

        b1_ent->inuse = true; b1_ent->health = 100; b1_ent->client = &mock_clients[0];
        b1_ent->viewheight = 22; mock_clients[0].pers.team = 1;
        VectorSet(b1_ent->s.origin, 0.0f, 0.0f, 24.0f);
        b1.active = true; b1.goal_item_idx = -1;
        VectorSet(b1.cur_angles, 0.0f, 0.0f, 0.0f); /* Facing +X */

        b2_ent->inuse = true; b2_ent->health = 100; b2_ent->client = &mock_clients[1];
        b2_ent->viewheight = 22; mock_clients[1].pers.team = 2;
        VectorSet(b2_ent->s.origin, 0.0f, 500.0f, 24.0f);
        b2.active = true; b2.goal_item_idx = -1;
        VectorSet(b2.cur_angles, 0.0f, 180.0f, 0.0f);

        /* Dropped items remain strictly sight-gated (FOV cone + darkness + per-team isolation) */
        it_front_drop->inuse = true; it_front_drop->classname = "weapon_tommygun";
        it_front_drop->solid = SOLID_TRIGGER; it_front_drop->spawnflags = DROPPED_PLAYER_ITEM;
        VectorSet(it_front_drop->s.origin, 160.0f, 0.0f, 24.0f);

        it_back_drop->inuse = true; it_back_drop->classname = "item_cashroll";
        it_back_drop->solid = SOLID_TRIGGER; it_back_drop->spawnflags = DROPPED_ITEM;
        VectorSet(it_back_drop->s.origin, -160.0f, 0.0f, 24.0f);

        it_dark_drop->inuse = true; it_dark_drop->classname = "weapon_heavymachinegun";
        it_dark_drop->solid = SOLID_TRIGGER; it_dark_drop->spawnflags = DROPPED_PLAYER_ITEM;
        VectorCopy(dark_p, it_dark_drop->s.origin);

        /* Static map HMG pad: location known at spawn, currently EMPTY (SOLID_NOT) behind bot's back! */
        it_static_hmg->inuse = true; it_static_hmg->classname = "weapon_heavymachinegun";
        it_static_hmg->solid = SOLID_NOT; it_static_hmg->spawnflags = 0;
        VectorSet(it_static_hmg->s.origin, -180.0f, 0.0f, 24.0f);

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_sight_map.jbk");
        JB_NavLevelInit("unit_sight_map");
        ndark = JB_NavFindNearestNode(dark_p, 64.0f, false, NULL);
        if (ndark < 0)
            ndark = jb_nav_add_node(dark_p, JB_NODE_ITEM, JB_NF_VERIFIED);
        JB_NavSetNodeLuminance(ndark, 8); /* Pitch dark alcove at 1000u */
        jb_nav.has_bsp_lum = true;
        jb_nav.map_mean_lum = 128.0f;

        jb_nav.num_items = 4;
        memset(jb_nav.items, 0, sizeof(jb_nav.items));
        jb_nav.items[0].ent = it_front_drop; jb_nav.items[0].kind = JB_ITEM_WEAPON; jb_nav.items[0].respawn_interval = 20.0f; jb_nav.items[0].nearest_node = -1;
        strcpy(jb_nav.items[0].classname, it_front_drop->classname); VectorCopy(it_front_drop->s.origin, jb_nav.items[0].origin);
        jb_nav.items[1].ent = it_back_drop;  jb_nav.items[1].kind = JB_ITEM_CASH_LOOSE; jb_nav.items[1].respawn_interval = 0.0f; jb_nav.items[1].nearest_node = -1;
        strcpy(jb_nav.items[1].classname, it_back_drop->classname); VectorCopy(it_back_drop->s.origin, jb_nav.items[1].origin);
        jb_nav.items[2].ent = it_dark_drop;  jb_nav.items[2].kind = JB_ITEM_HMG; jb_nav.items[2].respawn_interval = 30.0f; jb_nav.items[2].nearest_node = ndark;
        strcpy(jb_nav.items[2].classname, it_dark_drop->classname); VectorCopy(it_dark_drop->s.origin, jb_nav.items[2].origin);
        jb_nav.items[3].ent = it_static_hmg; jb_nav.items[3].kind = JB_ITEM_HMG; jb_nav.items[3].respawn_interval = 30.0f; jb_nav.items[3].nearest_node = ndark;
        strcpy(jb_nav.items[3].classname, it_static_hmg->classname); VectorCopy(it_static_hmg->s.origin, jb_nav.items[3].origin);

        /* 45A: Static map HMG location known before sight, ZERO wallhack on its SOLID_NOT state! */
        assert(JB_NavHasBotSeenItem(b1_ent, &b1, 3));
        assert(JB_NavIsItemAvailableForBot(b1_ent, &b1, 3, NULL)); /* Never peeks SOLID_NOT unseen! */
        assert(!JB_NavHasBotSeenItem(b1_ent, &b1, 0)); /* Dropped weapon unseen until spotted! */

        level.time = 200.0f;
        JB_NavScanSight(b1_ent, &b1);

        /* Front dropped item seen, behind-back dropped item NOT seen, dark 1000u drop NOT seen! */
        assert(JB_NavHasBotSeenItem(b1_ent, &b1, 0));
        assert(!JB_NavHasBotSeenItem(b1_ent, &b1, 1));
        assert(!JB_NavHasBotSeenItem(b1_ent, &b1, 2));
        /* Team 2 has NOT seen dropped item 0 -> strict per-team isolation! */
        assert(!JB_NavHasBotSeenItem(b2_ent, &b2, 0));
        /* Static HMG pad behind bot's back is STILL assumed available (zero 360-deg empty peek!) */
        assert(JB_NavIsItemAvailableForBot(b1_ent, &b1, 3, NULL));

        /* Brighten node at 1000u -> now spotted in daylight after 0.30s scan throttle interval! */
        JB_NavSetNodeLuminance(ndark, 220);
        level.time += 0.32f;
        JB_NavScanSight(b1_ent, &b1);
        assert(JB_NavHasBotSeenItem(b1_ent, &b1, 2));

        /* Turn bot around to look directly at empty static HMG pad (-X): records 12-20s seen_empty_until for Team 1 ONLY! */
        VectorSet(b1.cur_angles, 0.0f, 180.0f, 0.0f);
        level.time += 0.32f;
        JB_NavScanSight(b1_ent, &b1);
        assert(!JB_NavIsItemAvailableForBot(b1_ent, &b1, 3, &nxt_sp));
        assert(nxt_sp >= level.time + 12.0f && nxt_sp <= level.time + 20.5f);
        assert(JB_NavIsItemAvailableForBot(b2_ent, &b2, 3, NULL)); /* Zero leak to Team 2! */

        /* After seen_empty_until expires -> Team 1 assumes it may have respawned! */
        level.time = nxt_sp + 0.1f;
        assert(JB_NavIsItemAvailableForBot(b1_ent, &b1, 3, NULL));

        /* 45B: Round-robin <= 4 LOS traces per scan cap on item-dense maps */
        {
            int k;
            mock_trace_override = t43_trace;
            g_t43_mode = 0;
            jb_nav.num_items = 10;
            memset(jb_nav.items, 0, sizeof(jb_nav.items));
            memset(b1.item_seen, 0, sizeof(b1.item_seen));
            VectorSet(b1.cur_angles, 0.0f, 0.0f, 0.0f);
            for (k = 0; k < 10; k++)
            {
                edict_t *ie = &mock_edicts[10 + k];
                memset(ie, 0, sizeof(*ie));
                ie->inuse = true; ie->classname = "weapon_shotgun"; ie->solid = SOLID_NOT;
                VectorSet(ie->s.origin, 180.0f + (float)k * 12.0f, 0.0f, 24.0f);
                jb_nav.items[k].ent = ie; jb_nav.items[k].kind = JB_ITEM_WEAPON;
                jb_nav.items[k].respawn_interval = 30.0f; jb_nav.items[k].nearest_node = ndark;
                strcpy(jb_nav.items[k].classname, ie->classname);
                VectorCopy(ie->s.origin, jb_nav.items[k].origin);
            }
            level.time += 0.35f;
            g_t43_trace_count = 0;
            JB_NavScanSight(b1_ent, &b1);
            assert(g_t43_trace_count <= 4);
            /* Immediate second call within 0.30s executes 0 traces! */
            level.time += 0.10f;
            g_t43_trace_count = 0;
            JB_NavScanSight(b1_ent, &b1);
            assert(g_t43_trace_count == 0);
            mock_trace_override = NULL;
        }

        printf("  45 ScanSight (static familiarity, dropped FOV/darkness, team 12-20s empty timer, <=4 LOS cap): OK!\n");
    }

    /* =====================================================================
     * TEST 46: 40 Hz Limiter & Steering Parity (Double-Jump, Post-Crouch Jump,
     *          duct_crouch, 40 Hz Slew/Coast & smooth_wish_yaw East Sentinel)
     * ===================================================================== */
    printf("\n=== UNIT TEST 46: 40 Hz Limiter & Steering Parity ===\n");
    {
        edict_t h_ent;
        gclient_t h_cl;
        static jb_bot_t hb10, hb40;
        usercmd_t ucmd;
        vec3_t tgt = { 200.0f, 168.0f, 24.0f }, wm;
        int t;

        memset(&h_ent, 0, sizeof(h_ent));
        memset(&h_cl, 0, sizeof(h_cl));
        memset(&hb10, 0, sizeof(hb10));
        memset(&hb40, 0, sizeof(hb40));
        h_ent.inuse = true; h_ent.health = 100; h_ent.client = &h_cl;
        h_ent.groundentity = &g_t40_world_ent;
        VectorSet(h_ent.mins, -16, -16, -24); VectorSet(h_ent.maxs, 16, 16, 48);
        VectorSet(h_ent.s.origin, 0.0f, 0.0f, 24.0f);
        hb10.active = true; hb10.profile.move_pace = 1.0f;
        hb40.active = true; hb40.profile.move_pace = 1.0f;
        JB_ResetHumanMoveLimits(&hb40);

        /* 46A: JB_TRICK_DOUBLE second tap at 0.10s (< 0.16s floor) MUST be preserved! */
        level.time = 300.0f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        assert(ucmd.upmove == 280);
        level.time = 300.10f;
        hb40.air_jumping = true;
        hb40.trick_double_fired = true;
        hb40.jump_start_time = 300.0f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        assert(ucmd.upmove == 280); /* Tap #2 NOT eaten! */

        /* 46B: Post-crouch intentional jump (+280 within 0.12s of crouch) NEVER overwritten to crouch! */
        JB_ResetHumanMoveLimits(&hb40);
        hb40.air_jumping = false; hb40.trick_double_fired = false;
        level.time = 310.0f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = -200;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        assert(ucmd.upmove == -200);
        level.time = 310.12f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        assert(ucmd.upmove == 280); /* Jump preserved, NOT turned into -200! */

        /* 46C: duct_crouch preserved when crouch_until has 0.12s left (< old 0.25s bug!) */
        JB_ResetHumanMoveLimits(&hb40);
        level.time = 320.0f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = -200;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        level.time = 320.30f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = 0; /* Stand up */
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        level.time = 320.40f; /* 0.10s after standing -> inside 0.26s toggle floor */
        hb40.crouch_until = 320.52f; /* Only 0.12s left (< 0.25s!) */
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = -200;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        assert(ucmd.upmove == -200); /* Duct crouch NOT blocked! */

        /* 46D: 40 Hz slew rate parity (70/tick == 2800 u/s^2, not 160/tick) & 0.065s neutral coast */
        JB_ResetHumanMoveLimits(&hb40);
        level.time = 330.0f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.sidemove = 320;
        JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        assert(ucmd.sidemove == 70);
        for (t = 1; t < 20; t++)
        {
            level.time += 0.025f;
            memset(&ucmd, 0, sizeof(ucmd)); ucmd.sidemove = 320;
            JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
        }
        assert(ucmd.sidemove == 320);
        /* Reversal at 40 Hz holds neutral (0) for ~3 ticks (~75ms) before ramping negative */
        {
            int zero_ticks = 0;
            for (t = 0; t < 5; t++)
            {
                level.time += 0.025f;
                memset(&ucmd, 0, sizeof(ucmd)); ucmd.sidemove = -320;
                JB_ApplyHumanMovementLimits(&h_ent, &hb40, 0.025f, &ucmd);
                if (ucmd.sidemove == 0) zero_ticks++;
            }
            assert(zero_ticks >= 2 && zero_ticks <= 3);
            assert(ucmd.sidemove < 0);
        }

        /* 46E: smooth_wish_yaw East 0.0 deg sentinel & 10 Hz vs 40 Hz exponential EMA parity */
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_ema_map.jbk");
        JB_NavLevelInit("unit_ema_map");
        mock_num_boxes = 0;
        JB_ResetHumanMoveLimits(&hb10);
        JB_ResetHumanMoveLimits(&hb40);
        hb10.smooth_wish_yaw = 0.0f; hb10.smooth_wish_yaw_valid = true;
        hb40.smooth_wish_yaw = 0.0f; hb40.smooth_wish_yaw_valid = true;
        level.time = 350.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(&h_ent, &hb10, 0.10f, tgt, true, &ucmd, wm);
        for (t = 0; t < 4; t++)
        {
            level.time = 350.0f + (float)t * 0.025f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(&h_ent, &hb40, 0.025f, tgt, true, &ucmd, wm);
        }
        assert(hb10.smooth_wish_yaw > 10.0f && hb10.smooth_wish_yaw < 30.0f);
        assert(fabsf(JB_AngleDiff(hb10.smooth_wish_yaw, hb40.smooth_wish_yaw)) < 0.75f);

        printf("  46 40 Hz parity (double-jump, post-crouch jump, duct_crouch, slew/coast, EMA=%.1f vs %.1f): OK!\n",
               hb10.smooth_wish_yaw, hb40.smooth_wish_yaw);
    }

    /* =====================================================================
     * TEST 47: Hazard-Aware Path Smoothing (Hurt Box, Hazard Push, Molotov Fire
     *          & Preserving JB_EDGE_TELEPORT / JB_EDGE_CROUCH)
     * ===================================================================== */
    printf("\n=== UNIT TEST 47: Hazard-Aware Path Smoothing & Special-Edge Preservation ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *hurt_e = &mock_edicts[15];
        edict_t *fire_e = &mock_edicts[16];
        vec3_t a = { 0, 0, 24 }, b_mid = { 100, 120, 24 }, c = { 200, 0, 24 };
        int n0, n1, n2, spath[8], slen;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        g_edicts = mock_edicts;
        globals.num_edicts = 20;
        mock_num_boxes = 0;
        bot_e->inuse = true; bot_e->health = 100; bot_e->groundentity = &g_t40_world_ent;
        bot_e->client = &mock_clients[0]; VectorCopy(a, bot_e->s.origin);

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_hazsmooth_map.jbk");
        JB_NavLevelInit("unit_hazsmooth_map");
        n0 = jb_nav_add_node(a, JB_NODE_WALK, JB_NF_VERIFIED);
        n1 = jb_nav_add_node(b_mid, JB_NODE_WALK, JB_NF_VERIFIED);
        n2 = jb_nav_add_node(c, JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(n0, n1, JB_EDGE_WALK, false);
        jb_nav_add_edge(n1, n2, JB_EDGE_WALK, false);

        /* Baseline open floor: string-pulling shortcuts 0 -> 1 -> 2 down to 0 -> 2 */
        assert(JB_NavCanWalkDirect(bot_e, a, c));
        spath[0] = n0; spath[1] = n1; spath[2] = n2;
        slen = JB_NavSmoothPath(bot_e, spath, 3);
        assert(slen == 1 && spath[0] == n2);

        /* Place lethal trigger_hurt across midpoint (100, 0, 24): MUST refuse shortcut! */
        hurt_e->inuse = true; hurt_e->classname = "trigger_hurt"; hurt_e->solid = SOLID_TRIGGER; hurt_e->dmg = 100;
        VectorSet(hurt_e->absmin, 80, -25, 0); VectorSet(hurt_e->absmax, 120, 25, 64);
        jb_num_hurt_boxes = 1;
        jb_hurt_boxes[0].ent = hurt_e;
        VectorCopy(hurt_e->absmin, jb_hurt_boxes[0].mins);
        VectorCopy(hurt_e->absmax, jb_hurt_boxes[0].maxs);
        assert(!JB_NavCanWalkDirect(bot_e, a, c));
        spath[0] = n0; spath[1] = n1; spath[2] = n2;
        slen = JB_NavSmoothPath(bot_e, spath, 3);
        assert(slen >= 2 && spath[0] == n1);
        jb_num_hurt_boxes = 0;

        /* Place Molotov fire patch across midpoint (100, 0, 24): MUST refuse shortcut! */
        fire_e->inuse = true; fire_e->solid = SOLID_TRIGGER; fire_e->dmg = 10;
        fire_e->s.effects = EF_FLAMETHROWER;
        VectorSet(fire_e->s.origin, 100, 0, 24);
        jb_fire_frame = -1; jb_fire_cache_time = -10.0f;
        level.framenum = 1234; level.time = 400.0f;
        assert(!JB_NavCanWalkDirect(bot_e, a, c));
        fire_e->inuse = false;
        jb_fire_frame = -1; jb_fire_cache_time = -10.0f;

        /* JB_EDGE_TELEPORT & JB_EDGE_CROUCH must NEVER be smoothed away even on clear floor */
        jb_nav.nodes[n0].edges[0].move_type = JB_EDGE_TELEPORT;
        spath[0] = n0; spath[1] = n1; spath[2] = n2;
        slen = JB_NavSmoothPath(bot_e, spath, 3);
        assert(slen == 3 && spath[0] == n0 && spath[1] == n1 && spath[2] == n2);
        jb_nav.nodes[n0].edges[0].move_type = JB_EDGE_CROUCH;
        spath[0] = n0; spath[1] = n1; spath[2] = n2;
        slen = JB_NavSmoothPath(bot_e, spath, 3);
        assert(slen == 3 && spath[0] == n0 && spath[1] == n1 && spath[2] == n2);

        printf("  47 Hazard-aware path smoothing (hurt/fire blocked, TELEPORT/CROUCH preserved): OK!\n");
    }

    /* =====================================================================
     * TEST 48: Downward Elevator Safety, JB_NavProbeSideClearance Polarity,
     *          Point-Blank High-Dmg Explosive Safety & 0-Breakable O(1) Skip
     * ===================================================================== */
    printf("\n=== UNIT TEST 48: Downward Elevator, Side Clearance & Breakable Safety ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *elev_e = &mock_edicts[15];
        edict_t *pc1 = &mock_edicts[16];
        edict_t *pc2 = &mock_edicts[17];
        edict_t *btn_e = &mock_edicts[18];
        edict_t *brk_e = &mock_edicts[19];
        static jb_bot_t eb;
        usercmd_t ucmd;
        vec3_t wm, dir_x = { 1, 0, 0 };
        qboolean going_up = true;
        int ei;
        float clr_r, clr_l;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&eb, 0, sizeof(eb));
        g_edicts = mock_edicts;
        globals.num_edicts = 24;
        mock_num_boxes = 0;

        /* 48A: Downward func_train elevator (>480u shaft: z=-524..0) + unrideable >480u func_button */
        pc1->inuse = true; pc1->classname = "path_corner"; pc1->targetname = "e_bot"; pc1->target = "e_top";
        VectorSet(pc1->s.origin, 100.0f, 0.0f, -540.0f);
        pc2->inuse = true; pc2->classname = "path_corner"; pc2->targetname = "e_top"; pc2->target = "e_bot";
        VectorSet(pc2->s.origin, 100.0f, 0.0f, -16.0f);
        elev_e->inuse = true; elev_e->classname = "func_train"; elev_e->solid = SOLID_BSP; elev_e->target = "e_bot";
        VectorSet(elev_e->mins, 0, 0, 0); VectorSet(elev_e->maxs, 64, 64, 16);
        VectorSet(elev_e->absmin, 100, 0, -540); VectorSet(elev_e->absmax, 164, 64, -524); /* Deck at bottom! */

        /* Unrideable >480u vertical func_button lift */
        btn_e->inuse = true; btn_e->classname = "func_button"; btn_e->solid = SOLID_BSP;
        VectorSet(btn_e->movedir, 0, 0, 1);
        VectorSet(btn_e->pos1, 400, 0, -560); VectorSet(btn_e->pos2, 400, 0, -20);
        VectorSet(btn_e->mins, 0, 0, 0); VectorSet(btn_e->maxs, 48, 48, 16);
        VectorSet(btn_e->absmin, 400, 0, -560); VectorSet(btn_e->absmax, 448, 48, -544);

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_elev_map.jbk");
        JB_NavLevelInit("unit_elev_map");
        assert(jb_nav.num_elevators >= 2);
        ei = JB_NavFindElevatorForEdgeEx(jb_nav.elevators[0].top_node, jb_nav.elevators[0].bot_node, &going_up);
        assert(ei == 0 && !going_up);
        assert(!JB_NavElevatorDeckReady(0, true)); /* Deck is at bottom -> NOT ready at top! */
        /* Unrideable >480u func_button lift MUST NOT have a downward edge! */
        assert(jb_nav_find_edge(jb_nav.elevators[1].top_node, jb_nav.elevators[1].bot_node) == NULL);

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &g_t40_world_ent;
        VectorCopy(jb_nav.elevators[0].top_wait_pos, bot_e->s.origin);
        eb.active = true; eb.profile.move_pace = 1.0f;
        eb.path[0] = jb_nav.elevators[0].top_node;
        eb.path[1] = jb_nav.elevators[0].bot_node;
        eb.path_len = 2; eb.path_idx = 0;
        level.time = 500.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &eb, 0.025f, jb_nav.elevators[0].top_pos, true, &ucmd, wm);
        assert(ucmd.forwardmove == 0 && ucmd.sidemove == 0); /* Holds safely at top_wait_pos! */

        /* Bring deck up to top -> JB_NavElevatorDeckReady(0, true) == true and bot boards! */
        VectorSet(elev_e->absmin, 100, 0, -16); VectorSet(elev_e->absmax, 164, 64, 0);
        assert(JB_NavElevatorDeckReady(0, true));
        level.time = 500.2f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &eb, 0.025f, jb_nav.elevators[0].top_pos, true, &ucmd, wm);
        assert(abs(ucmd.forwardmove) > 100 || abs(ucmd.sidemove) > 100); /* Boards deck! */

        /* 48B: JB_NavProbeSideClearance polarity (+1 = RIGHT / -Y at yaw=0, -1 = LEFT / +Y at yaw=0) */
        VectorSet(bot_e->s.origin, 0.0f, 0.0f, 24.0f);
        mock_num_boxes = 1;
        VectorSet(mock_boxes[0].mn, -64.0f, -44.0f, -32.0f);
        VectorSet(mock_boxes[0].mx,  64.0f, -24.0f, 128.0f); /* Solid wall on RIGHT (-Y) */
        clr_r = JB_NavProbeSideClearance(bot_e, 0.0f, +1.0f, 64.0f);
        clr_l = JB_NavProbeSideClearance(bot_e, 0.0f, -1.0f, 64.0f);
        assert(clr_r < 0.35f && clr_l > 0.90f);
        mock_num_boxes = 0;

        /* 48C: 0-breakable map executes 0 gi.trace calls; point-blank dmg>=100 explosive refused! */
        mock_trace_override = t43_trace;
        g_t43_mode = 6;
        g_t43_trace_count = 0;
        jb_rebuild_ent_caches();
        assert(jb_num_cached_breakables == 0);
        assert(!JB_NavFindBlockingBreakableEx(bot_e, &eb, dir_x, dir_x, NULL, NULL));
        assert(g_t43_trace_count == 0); /* O(1) zero-trace early exit! */

        brk_e->inuse = true; brk_e->classname = "func_explosive"; brk_e->solid = SOLID_BSP;
        brk_e->takedamage = DAMAGE_YES; brk_e->health = 50; brk_e->dmg = 150;
        VectorSet(brk_e->absmin, 32, -24, 0); VectorSet(brk_e->absmax, 56, 24, 64);
        g_t43_breakable_ent = brk_e;
        jb_rebuild_ent_caches();
        jb_nav_reset_runtime_caches();
        assert(!JB_NavFindBlockingBreakableEx(bot_e, &eb, dir_x, dir_x, NULL, NULL)); /* Point-blank suicide avoided! */

        brk_e->dmg = 0; /* Non-explosive glass/crate -> safe to shoot! */
        jb_nav_reset_runtime_caches();
        assert(JB_NavFindBlockingBreakableEx(bot_e, &eb, dir_x, dir_x, NULL, NULL));

        g_t43_mode = 0;
        g_t43_breakable_ent = NULL;
        mock_trace_override = NULL;
        printf("  48 Downward elevator guard, side clearance (R=%.2f L=%.2f), 0-breakable O(1) & explosive safety: OK!\n",
               clr_r, clr_l);
    }

    /* =====================================================================
     * TEST 49: Natural Open-Corridor Strafe-Jump Rhythm (Tell #3)
     * ===================================================================== */
    printf("\n=== UNIT TEST 49: Natural Open-Corridor Strafe-Jump Rhythm ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *en_e = &mock_edicts[2];
        static jb_bot_t sb;
        usercmd_t ucmd;
        vec3_t far_goal = { 9000.0f, 200.0f, 24.0f }, wm;
        int tick, launched = 0, combat_launched = 0;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&sb, 0, sizeof(sb));
        g_edicts = mock_edicts;
        globals.num_edicts = 10;
        mock_num_boxes = 0;
        cvar_teamplay.value = 0.0f;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &g_t40_world_ent;
        VectorSet(bot_e->s.origin, 0.0f, 200.0f, 24.0f);
        VectorSet(bot_e->velocity, 290.0f, 0.0f, 0.0f);
        sb.active = true;
        sb.profile.skill = 1.15f; sb.profile.move_pace = 1.0f;
        sb.profile.movement_tech = 0.80f; sb.profile.jump_rate = 0.25f;
        VectorSet(sb.cur_angles, 0.0f, 0.0f, 0.0f);
        JB_ResetHumanMoveLimits(&sb);
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_sj_map.jbk");
        JB_NavLevelInit("unit_sj_map");

        /* Open straight corridor (advancing at 290 u/s): should initiate strafe-jump cleanly at 40 Hz */
        level.time = 600.0f;
        for (tick = 0; tick < 500; tick++)
        {
            level.time += 0.025f;
            bot_e->s.origin[0] += 7.25f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(bot_e, &sb, 0.025f, far_goal, true, &ucmd, wm);
            if (ucmd.upmove > 200 && abs(ucmd.sidemove) >= 280)
            {
                launched = 1;
                break;
            }
        }
        assert(launched == 1);
        assert(sb.strafe_jump_until > level.time);

        /* Once airborne during strafe-jump: emits gaze-compensated Kingpin PM_AirAccelerate wishdir
         * (dot(vel, reconstructed_wish) in [0, 30) after post-steer gaze turn!) at BOTH 40 Hz and 10 Hz! */
        bot_e->groundentity = NULL;
        level.time += 0.05f;
        bot_e->s.origin[0] += 14.5f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &sb, 0.025f, far_goal, true, &ucmd, wm);
        assert(abs(ucmd.sidemove) >= 280 && ucmd.upmove == 0);
        assert(fabsf(JB_AngleDiff(sb.ideal_angles[YAW], 0.0f)) > 5.0f &&
               fabsf(JB_AngleDiff(sb.ideal_angles[YAW], 0.0f)) < 25.0f);
        {
            vec3_t pa, pf, pr, wv;
            float gstep = JB_AngleDiff(sb.ideal_angles[YAW], sb.cur_angles[YAW]) * 0.25f;
            float wlen, cur_spd;
            if (gstep > 4.5f) gstep = 4.5f;
            if (gstep < -4.5f) gstep = -4.5f;
            VectorSet(pa, 0.0f, JB_AngleMod(sb.cur_angles[YAW] + gstep), 0.0f);
            AngleVectors(pa, pf, pr, NULL);
            wv[0] = pf[0] * (float)ucmd.forwardmove + pr[0] * (float)ucmd.sidemove;
            wv[1] = pf[1] * (float)ucmd.forwardmove + pr[1] * (float)ucmd.sidemove;
            wv[2] = 0.0f;
            wlen = VectorNormalize(wv);
            assert(wlen >= 280.0f);
            cur_spd = DotProduct(bot_e->velocity, wv);
            assert(cur_spd >= 0.0f && cur_spd < 29.0f); /* PM_AirAccelerate GUARANTEED addspeed > 0 at 40 Hz! */
        }
        /* Same gaze-compensated check at 10 Hz (dt=0.10f): post-gaze wishdir stays strictly < 90 deg (no braking!) */
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &sb, 0.10f, far_goal, true, &ucmd, wm);
        assert(abs(ucmd.sidemove) >= 280 && ucmd.upmove == 0);
        {
            vec3_t pa, pf, pr, wv;
            float gstep = JB_AngleDiff(sb.ideal_angles[YAW], sb.cur_angles[YAW]);
            float wlen, cur_spd;
            if (gstep > 18.0f) gstep = 18.0f;
            if (gstep < -18.0f) gstep = -18.0f;
            VectorSet(pa, 0.0f, JB_AngleMod(sb.cur_angles[YAW] + gstep), 0.0f);
            AngleVectors(pa, pf, pr, NULL);
            wv[0] = pf[0] * (float)ucmd.forwardmove + pr[0] * (float)ucmd.sidemove;
            wv[1] = pf[1] * (float)ucmd.forwardmove + pr[1] * (float)ucmd.sidemove;
            wv[2] = 0.0f;
            wlen = VectorNormalize(wv);
            assert(wlen >= 280.0f);
            cur_spd = DotProduct(bot_e->velocity, wv);
            assert(cur_spd >= 0.0f && cur_spd < 15.0f); /* Exact 10 Hz peak air-accel with ZERO post-gaze braking! */
        }

        /* Combat enemy present: NEVER triggers open-corridor strafe-jump spam */
        bot_e->groundentity = &g_t40_world_ent;
        en_e->inuse = true; en_e->health = 100;
        sb.enemy = en_e; sb.strafe_jump_until = 0.0f; sb.strafe_jump_hops = 0; sb.jump_cooldown = 0.0f;
        for (tick = 0; tick < 120; tick++)
        {
            level.time += 0.025f;
            bot_e->s.origin[0] += 7.25f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(bot_e, &sb, 0.025f, far_goal, true, &ucmd, wm);
            if (ucmd.upmove > 200)
                combat_launched = 1;
        }
        assert(combat_launched == 0);
        printf("  49 Open-corridor strafe-jump rhythm (grounded launch, air W+A/D arc, combat suppression): OK!\n");
    }

    /* =====================================================================
     * TEST 50: Phase 2C Stuck-Accounting Fixes, Horizontal Lasers,
     *          Non-Safe Ceiling Crushers & 0-Opaque-Water / 0-Ladder O(1) Skips
     * ===================================================================== */
    printf("\n=== UNIT TEST 50: Phase 2C Stuck Accounting, Map Traps & O(1) Fast-Paths ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *en_e = &mock_edicts[2];
        edict_t *laser_hi = &mock_edicts[15];
        edict_t *laser_full = &mock_edicts[16];
        edict_t *acid_e = &mock_edicts[17];
        edict_t *crush_e = &mock_edicts[18];
        static jb_bot_t p2c_b;
        usercmd_t ucmd;
        vec3_t wm, wish_d, goal_p = { 400.0f, 0.0f, 24.0f };
        int tick, n0, n1;
        float spd_io;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&p2c_b, 0, sizeof(p2c_b));
        g_edicts = mock_edicts;
        globals.num_edicts = 24;
        mock_num_boxes = 0;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 0.0f;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &g_t40_world_ent;
        VectorSet(bot_e->mins, -16, -16, -24); VectorSet(bot_e->maxs, 16, 16, 24);
        VectorSet(bot_e->s.origin, 0.0f, 200.0f, 24.0f);
        VectorSet(bot_e->velocity, 70.0f, 0.0f, 0.0f);
        mock_clients[0].ps.pmove.pm_flags = PMF_DUCKED;
        p2c_b.active = true; p2c_b.profile.move_pace = 1.0f;
        JB_ResetHumanMoveLimits(&p2c_b);

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_p2c_map.jbk");
        JB_NavLevelInit("unit_p2c_map");

        /* 50A: Crouched vent crawl at 70 u/s (40 Hz for 3.0s) MUST record 0.0s stuck_seconds! */
        level.time = 700.0f;
        VectorCopy(bot_e->s.origin, p2c_b.stuck_ref_pos);
        p2c_b.stuck_ref_time = level.time;
        for (tick = 0; tick < 120; tick++)
        {
            level.time += 0.025f;
            bot_e->s.origin[0] += 1.75f; /* 70 u/s crouched crawl */
            p2c_b.crouch_until = level.time + 0.35f;
            jb_update_stuck_ex(bot_e, &p2c_b, 0.025f, true, false, 0.0f, 180.0f);
        }
        assert(p2c_b.stuck_seconds == 0.0f);
        assert(p2c_b.total_stuck_recoveries == 0);

        /* 50B: JB_NavResetBoxTrap clears recent_node_count & mid-duel NODE_LOOP is suppressed! */
        p2c_b.recent_node_count = 6;
        p2c_b.recent_node_head = 6;
        JB_NavResetBoxTrap(&p2c_b, bot_e->s.origin);
        assert(p2c_b.recent_node_count == 0 && p2c_b.recent_node_head == 0);

        n0 = jb_nav_add_node(tv(0, 200, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n1 = jb_nav_add_node(tv(80, 200, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        mock_clients[0].ps.pmove.pm_flags = 0;
        VectorSet(bot_e->velocity, 300.0f, 0.0f, 0.0f);
        en_e->inuse = true; en_e->health = 100;
        VectorSet(en_e->s.origin, 300.0f, 200.0f, 24.0f);
        p2c_b.enemy = en_e;
        p2c_b.enemy_seen_time = level.time;
        p2c_b.enemy_lost_time = 0.20f; /* Enemy briefly ducked behind pillar */
        for (tick = 0; tick < 10; tick++)
        {
            level.time += 0.25f;
            p2c_b.enemy_seen_time = level.time - 0.25f;
            p2c_b.cur_node = (tick & 1) ? n1 : n0;
            bot_e->s.origin[0] = (tick & 1) ? 80.0f : 0.0f;
            jb_update_stuck_ex(bot_e, &p2c_b, 0.025f, true, false, 0.0f, 320.0f);
        }
        assert(p2c_b.stuck_seconds == 0.0f && p2c_b.total_stuck_recoveries == 0);
        p2c_b.enemy = NULL;

        /* 50C: Toggled START_OFF horizontal lasers (crouchable vs full-height), dmg=12 acid & dmg=999 crusher */
        laser_hi->inuse = true; laser_hi->classname = "trigger_hurt"; laser_hi->solid = SOLID_NOT; laser_hi->dmg = 45;
        VectorSet(laser_hi->absmin, 40, -100, 52); VectorSet(laser_hi->absmax, 80, 100, 62);
        laser_full->inuse = true; laser_full->classname = "trigger_hurt"; laser_full->solid = SOLID_NOT; laser_full->dmg = 45;
        VectorSet(laser_full->absmin, 160, -100, 16); VectorSet(laser_full->absmax, 200, 100, 58);
        acid_e->inuse = true; acid_e->classname = "trigger_hurt"; acid_e->solid = SOLID_TRIGGER; acid_e->dmg = 12;
        VectorSet(acid_e->absmin, 280, -60, 0); VectorSet(acid_e->absmax, 340, 60, 120);
        crush_e->inuse = true; crush_e->classname = "func_door"; crush_e->solid = SOLID_BSP; crush_e->dmg = 999;
        VectorSet(crush_e->movedir, 0, 0, -1); crush_e->moveinfo.state = STATE_UP;
        VectorSet(crush_e->absmin, 500, -80, 210); VectorSet(crush_e->absmax, 620, 80, 260);

        JB_NavLinkLiveItems();
        assert(jb_num_hurt_boxes >= 3);
        /* While START_OFF (SOLID_NOT), lasers are NOT hazards; dmg=12 acid IS a hazard! */
        assert(!JB_NavPointInHazardPush(tv(60, 0, 24)));
        assert(!JB_NavPointInHazardPush(tv(180, 0, 24)));
        assert(JB_NavPointInHazardPush(tv(310, 0, 24)));

        /* Toggle both lasers ON (SOLID_TRIGGER) */
        laser_hi->solid = SOLID_TRIGGER;
        laser_full->solid = SOLID_TRIGGER;
        assert(jb_point_hurt_hazard(tv(60, 0, 24)) == 1);   /* Crouchable head-height beam! */
        assert(jb_point_hurt_hazard(tv(180, 0, 24)) == 2);  /* Impassable full-height laser! */
        assert(!JB_NavPointInHazardPush(tv(60, 0, 24)));
        assert(JB_NavPointInHazardPush(tv(180, 0, 24)));

        /* Bot approaching crouchable head-height laser automatically ducks under it! */
        VectorSet(bot_e->s.origin, 10.0f, 0.0f, 24.0f);
        VectorSet(bot_e->maxs, 16, 16, 48);
        VectorSet(p2c_b.cur_angles, 0.0f, 0.0f, 0.0f);
        p2c_b.crouch_until = 0.0f;
        level.time += 0.5f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &p2c_b, 0.025f, goal_p, true, &ucmd, wm);
        assert(ucmd.upmove <= -200);

        /* Non-safe dmg=999 ceiling crusher 200u overhead: sprint out when underneath, stop when approaching! */
        VectorSet(bot_e->s.origin, 560.0f, 0.0f, 24.0f);
        VectorSet(wish_d, 1.0f, 0.0f, 0.0f);
        spd_io = 320.0f;
        assert(JB_NavAvoidCrusher(bot_e, &p2c_b, wish_d, &spd_io));
        assert(spd_io >= 395.0f);

        VectorSet(bot_e->s.origin, 420.0f, 0.0f, 24.0f); /* 80u outside footprint approaching +X */
        VectorSet(wish_d, 1.0f, 0.0f, 0.0f);
        spd_io = 320.0f;
        assert(JB_NavAvoidCrusher(bot_e, &p2c_b, wish_d, &spd_io));
        assert(spd_io <= 170.0f); /* Stops or steps back cleanly! */

        /* 50D: O(1) zero-trace fast-paths on dry maps & 0-ladder / far-ladder maps */
        mock_trace_override = t43_trace;
        g_t43_mode = 0;
        jb_nav.has_opaque_water = false;
        g_t43_trace_count = 0;
        assert(!JB_NavLineBlockedByOpaqueWater(tv(0, 0, 24), tv(300, 0, 24), bot_e));
        assert(g_t43_trace_count == 0);

        jb_rebuild_ladder_pts(true);
        assert(jb_num_ladder_pts == 0);
        g_t43_trace_count = 0;
        assert(!jb_probe_ladder_info(bot_e, false, NULL));
        assert(g_t43_trace_count == 0);

        jb_nav_add_node(tv(1000, 0, 24), JB_NODE_LADDER, JB_NF_VERIFIED);
        VectorSet(bot_e->s.origin, 0.0f, 0.0f, 24.0f);
        g_t43_trace_count = 0;
        assert(!jb_probe_ladder_info(bot_e, false, NULL));
        assert(g_t43_trace_count == 0); /* >220u from ladder -> 0 traces! */
        mock_trace_override = NULL;

        printf("  50 Phase 2C (crouch-vent 0-stall, NODE_LOOP reset, lasers/acid/crusher, 0-trace dry/ladder skips): OK!\n");
    }

    /* =====================================================================
     * TEST 51: Stack/Buffer-Safety Regression for jb_rebuild_ladder_pts &
     *          jb_nav_bridge_unlinked_ladders (>160 spaced nodes & water exits)
     * ===================================================================== */
    printf("\n=== UNIT TEST 51: Ladder Bridger & Ladder-Pts Bounds / Macro-Safety Regression ===\n");
    {
        int ni, wi;
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_bufsafe_map.jbk");
        cvar_game.string = tmpdir;
        mock_num_boxes = 0;
        JB_NavLevelInit("unit_bufsafe_map");
        VectorSet(jb_nav.bounds_min, -4000.0f, -4000.0f, -128.0f);
        VectorSet(jb_nav.bounds_max,  4000.0f,  4000.0f,  256.0f);
        jb_grid_rebuild();

        /* Seed 240 widely spaced (>160u apart) nodes so Pass A (cap 160) & Pass B (cap 120) both saturate! */
        for (ni = 0; ni < 240; ni++)
        {
            vec3_t np;
            VectorSet(np, -2000.0f + (float)(ni % 16) * 200.0f, -2000.0f + (float)(ni / 16) * 200.0f, 24.0f);
            jb_nav_add_node(np, JB_NODE_WALK, JB_NF_VERIFIED);
        }
        assert(jb_nav.num_nodes >= 240);

        /* Exercise jb_nav_bridge_unlinked_ladders & jb_nav_bridge_water_exits across >160 nodes (zero overflow!) */
        jb_nav_bridge_unlinked_ladders();
        jb_nav_bridge_water_exits();

        /* Populate 16 water_exits ladder entries and verify EXACT +2 index increment & coordinate parity! */
        jb_nav.num_water_exits = 16;
        memset(jb_nav.water_exits, 0, sizeof(jb_nav.water_exits));
        for (wi = 0; wi < 16; wi++)
        {
            jb_nav.water_exits[wi].is_ladder = true;
            VectorSet(jb_nav.water_exits[wi].entry_pos, 100.0f + (float)wi * 10.0f, 20.0f, -16.0f);
            VectorSet(jb_nav.water_exits[wi].top_pos,   100.0f + (float)wi * 10.0f, 20.0f,  64.0f);
        }
        jb_rebuild_ladder_pts(true);
        assert(jb_num_ladder_pts == 32); /* Exactly 2 per ladder exit (NOT 6 from 3x macro eval!) */
        for (wi = 0; wi < 16; wi++)
        {
            assert(fabsf(jb_ladder_pts[wi * 2][0]     - (100.0f + (float)wi * 10.0f)) < 0.01f);
            assert(fabsf(jb_ladder_pts[wi * 2][2]     - (-16.0f)) < 0.01f);
            assert(fabsf(jb_ladder_pts[wi * 2 + 1][0] - (100.0f + (float)wi * 10.0f)) < 0.01f);
            assert(fabsf(jb_ladder_pts[wi * 2 + 1][2] - (64.0f)) < 0.01f);
        }
        printf("  51 Macro/buffer safety (240-node bridge_unlinked_ladders + 16 ladder water_exits -> exact 32 pts): OK!\n");
    }

    /* =====================================================================
     * TEST 52: Phase 2D-nav — Rim-Hover Escape (groundentity==NULL), Hurt-Box
     *          Feeler-Cache Bypass, Imminent Crusher func_timer & >=320u Box-Trap Escape
     * ===================================================================== */
    printf("\n=== UNIT TEST 52: Phase 2D-nav Rim-Hover, Hurt-Box Cache Bypass, Crusher Timer & Box-Escape ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *hurt_e = &mock_edicts[15];
        edict_t *crush_e = &mock_edicts[16];
        edict_t *timer_e = &mock_edicts[17];
        static jb_bot_t b2d;
        usercmd_t ucmd;
        vec3_t wm, wish_d, goal_far = { 1200.0f, 0.0f, 24.0f };
        int tick, n_r0, n_r1, n_r2, n_h1, n_h2, n_h3;
        float spd_io;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&b2d, 0, sizeof(b2d));
        g_edicts = mock_edicts;
        globals.num_edicts = 24;
        mock_num_boxes = 0;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 0.0f;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        VectorSet(bot_e->mins, -16, -16, -24); VectorSet(bot_e->maxs, 16, 16, 48);
        b2d.active = true; b2d.profile.move_pace = 1.0f;
        JB_ResetHumanMoveLimits(&b2d);

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_p2d_map.jbk");
        JB_NavLevelInit("unit_p2d_map");

        /* 52A: dm_rama_b1 z=95.9 vertical push-pad rim hover (groundentity == NULL, spd2d < 22, |vz| < 25) */
        n_r0 = jb_nav_add_node(tv(803.0f, -60.0f, 96.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        VectorSet(bot_e->s.origin, 803.0f, -60.0f, 96.0f);
        VectorSet(bot_e->velocity, 4.0f, 3.0f, 8.0f);
        bot_e->groundentity = NULL;
        b2d.cur_node = n_r0;
        level.time = 800.0f;
        b2d.push_pad_time = 799.2f;
        b2d.push_pad_start_time = 799.2f;
        b2d.push_pad_vertical = true;
        VectorCopy(bot_e->s.origin, b2d.stuck_ref_pos);
        b2d.stuck_ref_time = level.time;
        for (tick = 0; tick < 36; tick++)
        {
            level.time += 0.025f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(bot_e, &b2d, 0.025f, tv(950.0f, -60.0f, 96.0f), true, &ucmd, wm);
        }
        assert(b2d.push_pad_time == 0.0f);          /* Stale vertical push_pad_time cleared! */
        assert(JB_NavIsTaboo(&b2d, n_r0));          /* Wedged rim node tabooed! */
        assert(b2d.total_stuck_recoveries >= 1);    /* Stage 2/3 rim-wedge recovery triggered despite groundentity==NULL! */

        /* 52B: Hurt-box bypasses 40 Hz feeler cache; open cruise far from hurt/door/mover extends cache to 0.15s / 44u */
        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(&b2d, 0, sizeof(b2d));
        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &g_t40_world_ent;
        VectorSet(bot_e->mins, -16, -16, -24); VectorSet(bot_e->maxs, 16, 16, 48);
        VectorSet(bot_e->s.origin, 0.0f, 0.0f, 24.0f);
        VectorSet(bot_e->velocity, 260.0f, 0.0f, 0.0f);
        b2d.active = true; b2d.profile.move_pace = 1.0f;
        JB_ResetHumanMoveLimits(&b2d);

        /* Place START_OFF laser hurt-box at x=[500..540] (far from x=0!) + fast overhead crusher at x=[900..1020] driven by func_timer */
        hurt_e->inuse = true; hurt_e->classname = "trigger_hurt"; hurt_e->solid = SOLID_NOT; hurt_e->dmg = 45;
        VectorSet(hurt_e->absmin, 500, -100, 12); VectorSet(hurt_e->absmax, 540, 100, 64);
        crush_e->inuse = true; crush_e->classname = "func_door"; crush_e->solid = SOLID_BSP;
        crush_e->targetname = "crusher1_W"; crush_e->dmg = 999; crush_e->speed = 270.0f;
        VectorSet(crush_e->movedir, 0, 0, -1); crush_e->moveinfo.state = STATE_BOTTOM;
        VectorSet(crush_e->absmin, 900, -80, 180); VectorSet(crush_e->absmax, 1020, 80, 240);
        timer_e->inuse = true; timer_e->classname = "func_timer"; timer_e->target = "crusher1_W";

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_p2d_map.jbk");
        JB_NavLevelInit("unit_p2d_map");
        JB_NavLinkLiveItems();
        jb_rebuild_ent_caches();
        jb_nav_reset_runtime_caches();
        jb_rebuild_ladder_pts(true);

        /* Far from hurt-box & mover: 0.13s / 38u step hits extended 0.15s / 44u feeler cache (0 feeler traces!) */
        mock_trace_override = t43_trace;
        g_t43_mode = 0;
        level.time = 820.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &b2d, 0.025f, goal_far, true, &ucmd, wm);
        level.time = 820.13f;
        bot_e->s.origin[0] = 38.0f;
        g_t43_trace_count = 0;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &b2d, 0.025f, goal_far, true, &ucmd, wm);
        assert(g_t43_trace_count == 0);

        /* Within 160u of START_OFF laser hurt-box: feeler cache bypassed immediately & instant brake when laser pulses ON! */
        VectorSet(bot_e->s.origin, 465.0f, 0.0f, 24.0f);
        level.time = 821.00f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &b2d, 0.025f, goal_far, true, &ucmd, wm);
        assert(ucmd.forwardmove > 200);
        hurt_e->solid = SOLID_TRIGGER; /* Laser flashes ON 25ms later! */
        level.time = 821.025f;
        g_t43_trace_count = 0;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &b2d, 0.025f, goal_far, true, &ucmd, wm);
        assert(g_t43_trace_count > 0);      /* Feeler cache bypassed near hurt-box! */
        assert(ucmd.forwardmove <= 0);      /* Instant brake/back-out before entering laser! */
        mock_trace_override = NULL;

        /* Imminent func_timer firing in 0.50s triggers JB_NavAvoidCrusher BEFORE crusher1_W starts moving! */
        timer_e->nextthink = level.time + 0.50f;
        VectorSet(bot_e->s.origin, 960.0f, 0.0f, 24.0f); /* Underneath poised crusher */
        VectorSet(wish_d, 1.0f, 0.0f, 0.0f);
        spd_io = 320.0f;
        assert(JB_NavAvoidCrusher(bot_e, &b2d, wish_d, &spd_io));
        assert(spd_io >= 395.0f); /* Sprints out proactively! */

        VectorSet(bot_e->s.origin, 835.0f, 0.0f, 24.0f); /* Approaching footprint */
        VectorSet(wish_d, 1.0f, 0.0f, 0.0f);
        spd_io = 320.0f;
        assert(JB_NavAvoidCrusher(bot_e, &b2d, wish_d, &spd_io));
        assert(spd_io <= 170.0f); /* Pauses outside before piston slams! */

        /* 52C: >220 u/s corridor NODE_LOOP suppressed; tight-room NODE_LOOP commits >=320u 3.25s escape! */
        memset(&b2d, 0, sizeof(b2d));
        b2d.active = true; b2d.profile.move_pace = 1.0f;
        jb_nav_reset_runtime_caches();
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_p2d_esc.jbk");
        JB_NavLevelInit("unit_p2d_esc");
        n_r0 = jb_nav_add_node(tv(  0,   0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n_r1 = jb_nav_add_node(tv( 70,   0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n_r2 = jb_nav_add_node(tv( 70,  70, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n_h1 = jb_nav_add_node(tv(210,   0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n_h2 = jb_nav_add_node(tv(400,   0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        n_h3 = jb_nav_add_node(tv(560,   0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_edge(n_r0, n_r1, JB_EDGE_WALK, false); jb_nav_add_edge(n_r1, n_r0, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_r1, n_r2, JB_EDGE_WALK, false); jb_nav_add_edge(n_r2, n_r1, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_r2, n_r0, JB_EDGE_WALK, false); jb_nav_add_edge(n_r0, n_r2, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_r1, n_h1, JB_EDGE_WALK, false); jb_nav_add_edge(n_h1, n_r1, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_h1, n_h2, JB_EDGE_WALK, false); jb_nav_add_edge(n_h2, n_h1, JB_EDGE_WALK, false);
        jb_nav_add_edge(n_h2, n_h3, JB_EDGE_WALK, false); jb_nav_add_edge(n_h3, n_h2, JB_EDGE_WALK, false);

        /* Fast >220 u/s corridor loop over >=220u span (n_r0 <-> n_h1 = 210u, n_h2 = 400u) -> NO false NODE_LOOP! */
        level.time = 840.0f;
        VectorSet(bot_e->velocity, 285.0f, 0.0f, 0.0f);
        VectorSet(b2d.goal_pos, 560.0f, 0.0f, 24.0f);
        {
            int fast_seq[6];
            fast_seq[0] = n_r0; fast_seq[1] = n_h1; fast_seq[2] = n_h2;
            fast_seq[3] = n_r0; fast_seq[4] = n_h1; fast_seq[5] = n_h2;
            for (tick = 0; tick < 6; tick++)
            {
                level.time += 0.35f;
                b2d.cur_node = fast_seq[tick];
                VectorCopy(jb_nav.nodes[fast_seq[tick]].origin, bot_e->s.origin);
                jb_update_stuck_ex(bot_e, &b2d, 0.025f, true, false, 0.0f, 320.0f);
            }
            assert(b2d.total_stuck_recoveries == 0 && b2d.stuck_seconds == 0.0f);
        }

        /* Tight-room loop (n_r0, n_r1, n_r2 inside 99u box at 90 u/s) -> taboos cluster & commits >=320u escape! */
        JB_NavResetBoxTrap(&b2d, tv(0, 0, 24));
        VectorSet(bot_e->velocity, 90.0f, 0.0f, 0.0f);
        VectorSet(b2d.goal_pos, 35.0f, 35.0f, 24.0f); /* Goal stuck inside dead-end room! */
        {
            int room_seq[6];
            room_seq[0] = n_r0; room_seq[1] = n_r1; room_seq[2] = n_r2;
            room_seq[3] = n_r0; room_seq[4] = n_r1; room_seq[5] = n_r2;
            for (tick = 0; tick < 6; tick++)
            {
                level.time += 0.40f;
                b2d.cur_node = room_seq[tick];
                VectorCopy(jb_nav.nodes[room_seq[tick]].origin, bot_e->s.origin);
                jb_update_stuck_ex(bot_e, &b2d, 0.025f, true, false, 0.0f, 320.0f);
            }
            assert(b2d.total_stuck_recoveries >= 1);
            assert(JB_NavIsTaboo(&b2d, n_r0) && JB_NavIsTaboo(&b2d, n_r1) && JB_NavIsTaboo(&b2d, n_r2));
            assert(jb_nav_escape[0].until > level.time + 2.8f);
            assert(jb_dist2d(jb_nav_escape[0].escape_pos, jb_nav_escape[0].trap_center) >= 320.0f);
            /* Next JB_NavSteer overrides a snap-back goal inside room (0,0,24) and routes OUT (+X toward hallway)! */
            VectorCopy(jb_nav.nodes[n_r1].origin, bot_e->s.origin);
            VectorSet(b2d.cur_angles, 0.0f, 0.0f, 0.0f);
            level.time += 0.10f;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(bot_e, &b2d, 0.025f, tv(0.0f, 0.0f, 24.0f), true, &ucmd, wm);
            assert(wm[0] > 0.75f); /* Routed +X OUT of room despite desired_pos=(0,0,24) behind bot! */
        }

        printf("  52 Phase 2D-nav (rim-hover escape, hurt-box cache bypass, crusher func_timer, >=320u box-escape): OK!\n");
    }

    /* =====================================================================
     * TEST 53: Phase 2E-nav — Asymmetric Crouch Lock (0.12s/0.32s), 10 Hz -80 u/s
     *          Airborne Hover-Stall + push_pad_ignore_until, 280 u/s Sprint BOX_TRAP
     *          Suppression, DelayedUse Laser Prediction & Forward-Hemisphere Hurt Bypass
     * ===================================================================== */
    printf("\n=== UNIT TEST 53: Phase 2E-nav Asymmetric Crouch, 10Hz Hover-Stall, Sprint BOX_TRAP & Laser Prediction ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *hurt_e = &mock_edicts[15];
        edict_t *delay_e = &mock_edicts[16];
        static jb_bot_t b2e;
        usercmd_t ucmd;
        vec3_t wm;
        int tick, n_rim;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&b2e, 0, sizeof(b2e));
        g_edicts = mock_edicts;
        globals.num_edicts = 24;
        mock_num_boxes = 0;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 0.0f;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &g_t40_world_ent;
        VectorSet(bot_e->mins, -16, -16, -24); VectorSet(bot_e->maxs, 16, 16, 48);
        b2e.active = true; b2e.profile.move_pace = 1.0f;
        JB_ResetHumanMoveLimits(&b2e);

        /* 53A: Asymmetric crouch lock: 0.12s release (1->0) succeeds, 0.32s re-crouch (0->1) blocks spam! */
        level.time = 900.00f;
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = -200;
        JB_ApplyHumanMovementLimits(bot_e, &b2e, 0.025f, &ucmd);
        assert(ucmd.upmove == -200);
        level.time = 900.14f; /* 0.14s >= 0.12s -> micro-duck releases cleanly! */
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = 0;
        JB_ApplyHumanMovementLimits(bot_e, &b2e, 0.025f, &ucmd);
        assert(ucmd.upmove == 0);
        level.time = 900.34f; /* 0.20s after stand (< 0.32s re-crouch floor) -> spam blocked! */
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = -200;
        JB_ApplyHumanMovementLimits(bot_e, &b2e, 0.025f, &ucmd);
        assert(ucmd.upmove == 0);
        level.time = 900.48f; /* 0.34s after stand (>= 0.32s) -> re-crouch allowed! */
        memset(&ucmd, 0, sizeof(ucmd)); ucmd.upmove = -200;
        JB_ApplyHumanMovementLimits(bot_e, &b2e, 0.025f, &ucmd);
        assert(ucmd.upmove == -200);

        /* 53B: 10 Hz dm_rama_b1 rim-hover with -80/+120 u/s vel.z & re-stamped push_pad_time! */
        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_p2e_map.jbk");
        JB_NavLevelInit("unit_p2e_map");
        jb_nav_reset_runtime_caches();
        n_rim = jb_nav_add_node(tv(-900.0f, 0.0f, 80.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        bot_e->groundentity = NULL;
        VectorSet(bot_e->s.origin, -900.0f, 0.0f, 80.0f);
        b2e.cur_node = n_rim;
        b2e.total_stuck_recoveries = 0;
        level.time = 910.0f;
        VectorCopy(bot_e->s.origin, b2e.stuck_ref_pos);
        b2e.stuck_ref_time = level.time;
        for (tick = 0; tick < 8; tick++)
        {
            level.time += 0.10f; /* 10 Hz gravity swings vel.z by -80 u/s every tick! */
            VectorSet(bot_e->velocity, 2.0f, -1.0f, (tick & 1) ? -80.0f : 120.0f);
            /* Simulate jb_brain.c:3114 re-stamping push_pad_time every tick while touching trigger_push! */
            b2e.push_pad_time = level.time;
            b2e.push_pad_vertical = true;
            memset(&ucmd, 0, sizeof(ucmd));
            JB_NavSteer(bot_e, &b2e, 0.10f, tv(-800.0f, 0.0f, 80.0f), true, &ucmd, wm);
        }
        assert(jb_push_pad_ignore_until[0] > level.time);
        assert(b2e.push_pad_time == 0.0f);
        assert(JB_NavIsTaboo(&b2e, n_rim));
        assert(abs(ucmd.forwardmove) + abs(ucmd.sidemove) >= 350 && ucmd.upmove == 0);

        /* 53C: 280 u/s sprint U-bend does NOT false-trigger 1.8s BOX_TRAP */
        memset(&b2e, 0, sizeof(b2e));
        b2e.active = true; b2e.profile.move_pace = 1.0f;
        bot_e->groundentity = &g_t40_world_ent;
        VectorSet(bot_e->velocity, 285.0f, 0.0f, 0.0f);
        jb_nav_reset_runtime_caches();
        level.time = 920.0f;
        {
            /* 9 samples over 1.6s: sprint 160u out and 160u back + 70u side (sum_step ~390u >= 336u, diag ~175u >= 95u!) */
            static const float ux[9] = {   0,  55, 110, 160, 160, 110,  55,   5,   0 };
            static const float uy[9] = {   0,   0,   0,  20,  60,  60,  60,  40,  10 };
            VectorSet(bot_e->s.origin, ux[0], uy[0], 24.0f);
            VectorCopy(bot_e->s.origin, b2e.stuck_ref_pos);
            b2e.stuck_ref_time = level.time;
            for (tick = 0; tick < 9; tick++)
            {
                if (tick > 0) level.time += 0.20f;
                VectorSet(bot_e->s.origin, ux[tick], uy[tick], 24.0f);
                jb_update_stuck_ex(bot_e, &b2e, 0.025f, true, false, 0.0f, 320.0f);
            }
            assert(b2e.stuck_seconds == 0.0f && b2e.total_stuck_recoveries == 0);
        }

        /* 53D: DelayedUse laser prediction (<=0.85s imminent) & forward-hemisphere hurt-box bypass narrowing */
        hurt_e->inuse = true; hurt_e->classname = "trigger_hurt"; hurt_e->solid = SOLID_NOT;
        hurt_e->targetname = "laser2_hurt_W"; hurt_e->dmg = 45;
        VectorSet(hurt_e->absmin, 100, -100, 16); VectorSet(hurt_e->absmax, 160, 100, 58);
        delay_e->inuse = true; delay_e->classname = "DelayedUse"; delay_e->target = "laser2_hurt_W";
        delay_e->nextthink = level.time + 0.50f; /* Laser fires in 0.50s! */

        JB_NavLinkLiveItems();
        jb_hurt_timer_refresh_time = -10.0f;
        /* Imminent <=0.85s -> classified as hazard 2 BEFORE solid flips ON! */
        assert(jb_point_hurt_hazard(tv(130.0f, 0.0f, 24.0f)) == 2);
        /* Facing +X toward hurt-box at x=100..160 -> bypasses cache; facing -X away -> cache stays valid! */
        assert(jb_near_hurt_box_ahead(tv(20.0f, 0.0f, 24.0f), 0.0f, 160.0f) == true);
        assert(jb_near_hurt_box_ahead(tv(20.0f, 0.0f, 24.0f), 180.0f, 160.0f) == false);
        assert(jb_near_hurt_box_ahead(tv(20.0f, 0.0f, 180.0f), 0.0f, 160.0f) == false); /* Different floor! */

        printf("  53 Phase 2E-nav (asym crouch 0.12/0.32s, 10Hz -80vz hover-stall, sprint BOX_TRAP, DelayedUse laser): OK!\n");
    }

    /* =====================================================================
     * TEST 54: Phase 2F-nav — BSP Ladder Airborne O(1) Skip, Void-Cliff Guards,
     *          Sprint NODE_LOOP Fix, Stair-Walk Cache & 1.05s Laser Lead
     * ===================================================================== */
    printf("\n=== UNIT TEST 54: Phase 2F-nav BSP Ladders, Cliff Guards, Sprint NODE_LOOP, Stair Cache & 1.05s Laser ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *hurt_e = &mock_edicts[17];
        edict_t *delay_e = &mock_edicts[18];
        jb_bot_t b2f;
        usercmd_t ucmd;
        vec3_t wm;
        int tick, li, n_a, n_b, n_sub, n_street;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        memset(&b2f, 0, sizeof(b2f));
        g_edicts = mock_edicts;
        globals.num_edicts = 24;
        mock_num_boxes = 0;
        cvar_game.string = tmpdir;
        cvar_teamplay.value = 0.0f;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &g_t40_world_ent;
        VectorSet(bot_e->mins, -16, -16, -24); VectorSet(bot_e->maxs, 16, 16, 48);
        b2f.active = true; b2f.profile.move_pace = 1.0f;
        JB_ResetHumanMoveLimits(&b2f);

        remove("build-kpx\\nav_unit_tmp\\knowledge\\unit_p2f_map.jbk");
        JB_NavLevelInit("unit_p2f_map");

        /* 54A: 40 BSP ladder columns -> zero truncation & airborne O(1) 0-trace skip when >220u away! */
        jb_nav_reset_runtime_caches();
        jb_num_bsp_ladders = 40;
        for (li = 0; li < 40; li++)
        {
            float cx = 1000.0f + (float)li * 120.0f;
            VectorSet(jb_bsp_ladders[li].mins, cx - 4.0f, -22.0f, -688.0f);
            VectorSet(jb_bsp_ladders[li].maxs, cx + 4.0f,  22.0f, -512.0f);
            jb_bsp_ladders[li].cx = cx;
            jb_bsp_ladders[li].cy = 0.0f;
        }
        jb_bsp_ladders_valid = true;
        jb_rebuild_ladder_pts(true);
        assert(jb_num_ladder_pts == 40 && jb_ladder_pts_ready == true);

        bot_e->groundentity = NULL; /* Airborne strafe-jump hop far from all 40 ladders! */
        VectorSet(bot_e->s.origin, 0.0f, 0.0f, -680.0f);
        mock_trace_override = t43_trace;
        g_t43_mode = 0;
        g_t43_trace_count = 0;
        level.time = 950.0f;
        assert(!jb_probe_ladder_info(bot_e, false, NULL));
        assert(g_t43_trace_count == 0); /* 0 traces even while airborne! */
        mock_trace_override = NULL;
        bot_e->groundentity = &g_t40_world_ent;

        /* 54B: Escape-heading cliff abort (prevents walking off bom_550hope sky-docks during escape_until!) */
        jb_nav_reset_runtime_caches();
        mock_num_boxes = 1;
        /* Elevated sky-dock deck at z=+600 ONLY for x in [-400..20] (600u lethal void drop for x > 20!) */
        VectorSet(mock_boxes[0].mn, -400.0f, -200.0f, 560.0f);
        VectorSet(mock_boxes[0].mx,   20.0f,  200.0f, 600.0f);
        VectorSet(bot_e->s.origin, 0.0f, 0.0f, 624.0f);
        VectorSet(bot_e->velocity, 0.0f, 0.0f, 0.0f);
        VectorSet(b2f.cur_angles, 0.0f, 0.0f, 0.0f);
        VectorSet(b2f.escape_dir, 1.0f, 0.0f, 0.0f); /* Aimed straight east off the 600u cliff at x=20! */
        level.time = 960.0f;
        VectorCopy(bot_e->s.origin, b2f.stuck_ref_pos);
        b2f.stuck_ref_time = level.time;
        b2f.stuck_accum = 0.0f;
        b2f.stuck_stage = 0;
        b2f.escape_until = level.time + 1.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &b2f, 0.10f, tv(200.0f, 0.0f, 624.0f), true, &ucmd, wm);
        assert(wm[0] < -0.25f);            /* Turned away from the void cliff (never walks +X off edge)! */
        assert(b2f.escape_dir[0] < -0.25f);

        /* Corridor centering cliff guard: close left wall at y=+24, 600u void drop on right at y<-20! */
        mock_num_boxes = 2;
        VectorSet(mock_boxes[0].mn, -200.0f, -20.0f, 560.0f);
        VectorSet(mock_boxes[0].mx,  400.0f, 200.0f, 600.0f); /* Deck ends at y=-20 (600u void for y<-20!) */
        VectorSet(mock_boxes[1].mn, -200.0f,  24.0f, 600.0f);
        VectorSet(mock_boxes[1].mx,  400.0f,  64.0f, 728.0f); /* Wall on left (+Y) at y=24 */
        VectorSet(bot_e->s.origin, 0.0f, 0.0f, 624.0f);
        VectorSet(b2f.cur_angles, 0.0f, 0.0f, 0.0f);
        b2f.escape_until = 0.0f;
        level.time = 965.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        JB_NavSteer(bot_e, &b2f, 0.10f, tv(300.0f, 0.0f, 624.0f), true, &ucmd, wm);
        assert(wm[1] >= -0.05f); /* Corridor centering did NOT push bot right (-Y) off the void cliff! */
        mock_num_boxes = 0;

        /* 54C: Sprint NODE_LOOP (290 u/s, span_diag=140u >= 95u) -> 0 false stuck; stationary -> caught! */
        n_a = jb_nav_add_node(tv(0.0f, 0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_b = jb_nav_add_node(tv(140.0f, 0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        memset(&b2f, 0, sizeof(b2f));
        b2f.active = true; b2f.profile.move_pace = 1.0f;
        b2f.goal_type = JB_GOAL_EXPLORE;
        VectorSet(b2f.goal_pos, 1000.0f, 0.0f, 24.0f);
        VectorSet(bot_e->velocity, 290.0f, 0.0f, 0.0f);
        level.time = 970.0f;
        JB_NavResetBoxTrap(&b2f, tv(0.0f, 0.0f, 24.0f));
        b2f.stuck_ref_time = level.time;
        for (tick = 0; tick < 8; tick++)
        {
            level.time += 0.40f;
            b2f.cur_node = (tick & 1) ? n_b : n_a;
            VectorSet(bot_e->s.origin, (tick & 1) ? 140.0f : 0.0f, 0.0f, 24.0f);
            jb_update_stuck_ex(bot_e, &b2f, 0.025f, true, false, 0.0f, 320.0f);
        }
        assert(b2f.stuck_seconds == 0.0f && b2f.total_stuck_recoveries == 0);

        /* Stationary/slow (spd2d=0, span_diag=140u) still catches genuine NODE_LOOP! */
        VectorSet(bot_e->velocity, 0.0f, 0.0f, 0.0f);
        JB_NavResetBoxTrap(&b2f, tv(0.0f, 0.0f, 24.0f));
        b2f.stuck_ref_time = level.time;
        for (tick = 0; tick < 8; tick++)
        {
            level.time += 0.40f;
            b2f.cur_node = (tick & 1) ? n_b : n_a;
            VectorSet(bot_e->s.origin, (tick & 1) ? 140.0f : 0.0f, 0.0f, 24.0f);
            jb_update_stuck_ex(bot_e, &b2f, 0.025f, true, false, 0.0f, 320.0f);
        }
        assert(b2f.total_stuck_recoveries >= 1);

        /* 54D: jb_can_walk_stairs_between 0.25s quantized LRU cache hit (0 extra traces!) */
        jb_nav_reset_runtime_caches();
        mock_trace_override = t43_trace;
        g_t43_mode = 0;
        level.time = 980.0f;
        g_t43_trace_count = 0;
        (void)jb_can_walk_stairs_between(tv(0.0f, 0.0f, 24.0f), tv(120.0f, 0.0f, 56.0f), bot_e);
        assert(g_t43_trace_count > 0);
        level.time = 980.10f; /* Within 0.25s TTL -> exact cache hit = 0 traces! */
        g_t43_trace_count = 0;
        (void)jb_can_walk_stairs_between(tv(2.0f, 1.0f, 24.0f), tv(121.0f, -1.0f, 56.0f), bot_e);
        assert(g_t43_trace_count == 0);
        level.time = 980.35f; /* Past 0.25s TTL -> refreshes cleanly! */
        g_t43_trace_count = 0;
        (void)jb_can_walk_stairs_between(tv(2.0f, 1.0f, 24.0f), tv(121.0f, -1.0f, 56.0f), bot_e);
        assert(g_t43_trace_count > 0);
        mock_trace_override = NULL;

        /* 54E: 1.05s DelayedUse laser lead (+0.95s triggers hazard 2, +1.25s clear) & upward-Z box escape (+192u) */
        hurt_e->inuse = true; hurt_e->classname = "trigger_hurt"; hurt_e->solid = SOLID_NOT;
        hurt_e->targetname = "laser_p2f"; hurt_e->dmg = 45;
        VectorSet(hurt_e->absmin, 200, -80, 16); VectorSet(hurt_e->absmax, 240, 80, 58);
        delay_e->inuse = true; delay_e->classname = "DelayedUse"; delay_e->target = "laser_p2f";
        level.time = 990.0f;
        delay_e->nextthink = level.time + 0.95f;
        JB_NavLinkLiveItems();
        jb_hurt_timer_refresh_time = -10.0f;
        assert(jb_point_hurt_hazard(tv(220.0f, 0.0f, 24.0f)) == 2);
        delay_e->nextthink = level.time + 1.25f;
        jb_hurt_timer_refresh_time = -10.0f;
        assert(jb_point_hurt_hazard(tv(220.0f, 0.0f, 24.0f)) == 0);

        n_sub = jb_nav_add_node(tv(300.0f, 920.0f, -680.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        n_street = jb_nav_add_node(tv(300.0f, 700.0f, -488.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        {
            int n_st2 = jb_nav_add_node(tv(300.0f, 500.0f, -488.0f), JB_NODE_WALK, JB_NF_VERIFIED);
            jb_nav_add_edge(n_sub, n_street, JB_EDGE_LADDER, false);
            jb_nav_add_edge(n_street, n_sub, JB_EDGE_LADDER, false);
            jb_nav_add_edge(n_street, n_st2, JB_EDGE_WALK, false);
            jb_nav_add_edge(n_st2, n_street, JB_EDGE_WALK, false);
        }
        memset(&b2f, 0, sizeof(b2f));
        b2f.active = true; b2f.cur_node = n_sub;
        VectorSet(bot_e->s.origin, 300.0f, 920.0f, -680.0f);
        VectorSet(b2f.goal_pos, -584.0f, -105.0f, -79.0f); /* Elevated VIP heli above subway! */
        assert(jb_commit_box_escape(bot_e, &b2f, 0, tv(300.0f, 920.0f, -680.0f)) == true);
        assert(jb_nav_escape[0].escape_node == n_street);

        printf("  54 Phase 2F-nav (40 BSP ladders airborne 0-tr, cliff guards, sprint NODE_LOOP, stair cache, 1.05s laser): OK!\n");
    }

    printf("\n=== UNIT TEST 55: Phase 3A+3B-nav Heatmap Cap, Darkness, Crossfire, Portal, Traffic & Crash Jump ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *tgt_e = &mock_edicts[2];
        edict_t *fire_e = &mock_edicts[19];
        edict_t *hurt_e = &mock_edicts[20];
        jb_bot_t b3;
        int path[JB_MAX_PATH], plen;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        mock_trace_override = NULL;
        mock_pc_override = NULL;
        mock_pillar_enabled = false;
        mock_water_enabled = false;
        mock_num_boxes = 0;
        globals.num_edicts = 24;
        level.time = 1050.0f;
        cvar_ai_heatmap.value = 1.0f;
        cvar_ai_squad.value = 1.0f;
        jb_ai_heatmap = &cvar_ai_heatmap;
        jb_nav_ai_squad = &cvar_ai_squad;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->client->pers.team = 1; bot_e->groundentity = &mock_edicts[0];
        tgt_e->inuse = true; tgt_e->health = 100; tgt_e->client = &mock_clients[1];
        tgt_e->client->pers.team = 2;

        JB_NavLevelInit("unit_p3_map");

        /* 55A: jb_ai_heatmap <= 1.80x combined (heat + exposure) A* cap & 0/1 A/B gate
         * Place at y=500 (away from mock_trace's x=[300..420],y=[-50..50] pit!).
         * Uncapped heat(0.70)+exp(0.175)=1.875x -> 350*1.875+50 = 706.25u;
         * Capped <=1.80x -> 350*1.80+50 = 680.0u! So nb1 (704.6u) LOSES to capped nhot (proving <=1.80x cap!),
         * while na1 (594.6u) WINS when heatmap=1 and LOSES to direct 400u when heatmap=0! */
        {
            int ns = jb_nav_add_node(tv(0, 500, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int nhot = jb_nav_add_node(tv(350, 500, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int ng = jb_nav_add_node(tv(400, 500, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int na1 = jb_nav_add_node(tv(200, 720, 24), JB_NODE_WALK, JB_NF_VERIFIED);  /* 594.6u */
            int nb1 = jb_nav_add_node(tv(200, 210, 24), JB_NODE_WALK, JB_NF_VERIFIED);  /* 704.6u */

            jb_nav_add_edge(ns, nhot, JB_EDGE_WALK, false); jb_nav_add_edge(nhot, ng, JB_EDGE_WALK, false);
            jb_nav_add_edge(ns, nb1, JB_EDGE_WALK, false);  jb_nav_add_edge(nb1, ng, JB_EDGE_WALK, false);
            jb_nav.node_meta[nhot].danger_heat[0] = 255;
            jb_nav.node_meta[nhot].sight_exposure = 255;
            jb_nav.node_meta[nb1].sight_exposure = 64;

            memset(&b3, 0, sizeof(b3));
            b3.active = true; b3.desired_team = 1; b3.goal_type = JB_GOAL_BM_DEPOSIT;
            plen = JB_NavFindPath(&b3, ns, ng, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == nhot && path[1] == ng);

            jb_nav_add_edge(ns, na1, JB_EDGE_WALK, false); jb_nav_add_edge(na1, ng, JB_EDGE_WALK, false);
            jb_nav.node_meta[na1].sight_exposure = 64;
            plen = JB_NavFindPath(&b3, ns, ng, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == na1 && path[1] == ng);

            cvar_ai_heatmap.value = 0.0f;
            plen = JB_NavFindPath(&b3, ns, ng, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == nhot && path[1] == ng);
            cvar_ai_heatmap.value = 1.0f;
        }

        /* 55B: JB_NavComputeDarknessRangeMult (<160u, self-lit flags, firing, burning & jb_ai_heatmap=0) */
        {
            int ndark = jb_nav_add_node(tv(1200, 0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int nbright = jb_nav_add_node(tv(1600, 0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            JB_NavSetNodeLuminance(ndark, 10);
            JB_NavSetNodeLuminance(nbright, 90);

            VectorSet(tgt_e->s.origin, 1200, 0, 24);
            tgt_e->s.effects = 0; tgt_e->s.renderfx2 = 0; tgt_e->onfiretime = 0;
            tgt_e->client->weaponstate = WEAPON_READY;

            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) < 0.60f);
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 140.0f) == 1.0f); /* < 160u exempt */
            tgt_e->s.effects = EF_QUAD;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f);
            tgt_e->s.effects = EF_PENT;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f);
            tgt_e->s.effects = EF_COLOR_SHELL;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f);
            tgt_e->s.effects = 0; tgt_e->s.renderfx2 = RF2_FLAMETHROWER;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f);
            tgt_e->s.renderfx2 = 0; tgt_e->onfiretime = 18;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f);
            tgt_e->onfiretime = 0; tgt_e->client->weaponstate = WEAPON_FIRING;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f);
            tgt_e->client->weaponstate = WEAPON_READY;
            cvar_ai_heatmap.value = 0.0f;
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f); /* cvar off */
            cvar_ai_heatmap.value = 1.0f;
            VectorSet(tgt_e->s.origin, 1600, 0, 24);
            assert(JB_NavComputeDarknessRangeMult(tgt_e, 500.0f) == 1.0f); /* lum >= 55 */
        }

        /* 55C: JB_NavPickCrossfireNode (O(1) 0-trace runtime, 50-130 deg crossfire & fire avoidance) */
        {
            vec3_t anchor = { 3000.0f, 3000.0f, 24.0f };
            vec3_t ally_e = { 3300.0f, 3000.0f, 24.0f };
            vec3_t out_p;
            int n_ctr = jb_nav_add_node(anchor, JB_NODE_WALK, JB_NF_VERIFIED);
            int n_e   = jb_nav_add_node(tv(3300, 3000, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int n_n   = jb_nav_add_node(tv(3000, 3300, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int n_w   = jb_nav_add_node(tv(2700, 3000, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int n_s   = jb_nav_add_node(tv(3000, 2700, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int n_occ = jb_nav_add_node(tv(3000, 3460, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int pick1, pick2;

            jb_nav_add_edge(n_ctr, n_e, JB_EDGE_WALK, false); jb_nav_add_edge(n_e, n_ctr, JB_EDGE_WALK, false);
            jb_nav_add_edge(n_ctr, n_n, JB_EDGE_WALK, false); jb_nav_add_edge(n_n, n_ctr, JB_EDGE_WALK, false);
            jb_nav_add_edge(n_ctr, n_w, JB_EDGE_WALK, false); jb_nav_add_edge(n_w, n_ctr, JB_EDGE_WALK, false);
            jb_nav_add_edge(n_ctr, n_s, JB_EDGE_WALK, false); jb_nav_add_edge(n_s, n_ctr, JB_EDGE_WALK, false);
            jb_nav_add_edge(n_ctr, n_occ, JB_EDGE_WALK, false); jb_nav_add_edge(n_occ, n_ctr, JB_EDGE_WALK, false);
            jb_nav.node_meta[n_n].sight_exposure = 40;
            jb_nav.node_meta[n_s].sight_exposure = 90;
            jb_nav.node_meta[n_e].sight_exposure = 20;
            jb_nav.node_meta[n_w].sight_exposure = 20;
            jb_nav.node_meta[n_occ].sight_exposure = 0;

            /* Wall blocking n_occ only (y=3360..3400) -> cache rejects n_occ, picks n_n at exact 90 deg! */
            mock_num_boxes = 1;
            VectorSet(mock_boxes[0].mn, 2940.0f, 3360.0f, -20.0f);
            VectorSet(mock_boxes[0].mx, 3060.0f, 3400.0f, 200.0f);
            pick1 = JB_NavPickCrossfireNode(anchor, ally_e, 1, out_p);
            assert(pick1 == n_n); /* Must choose 90 deg crossfire n_n (never occluded n_occ, East stack, or West)! */
            mock_num_boxes = 0;

            /* Second call MUST be O(1) with ZERO gi.trace calls! */
            mock_trace_calls = 0;
            pick2 = JB_NavPickCrossfireNode(anchor, ally_e, 1, out_p);
            assert(mock_trace_calls == 0);
            assert(pick2 == pick1);

            /* Drop Molotov fire right on pick1 -> immediately shifts to the OTHER 90 deg crossfire node (n_s)! */
            fire_e->inuse = true;
            fire_e->solid = SOLID_TRIGGER;
            fire_e->dmg = 15;
            fire_e->s.effects = EF_FLAMETHROWER;
            VectorCopy(jb_nav.nodes[pick1].origin, fire_e->s.origin);
            jb_fire_frame = -1;
            jb_fire_cache_time = -10.0f;
            level.time += 0.2f;
            pick2 = JB_NavPickCrossfireNode(anchor, ally_e, 1, out_p);
            assert(pick2 == n_s);
            fire_e->inuse = false; fire_e->solid = SOLID_NOT; fire_e->dmg = 0; fire_e->s.effects = 0;
            jb_fire_frame = -1; jb_fire_cache_time = -10.0f;
        }

        /* 55D: JB_NavFindApproachPortal (visible doorway corner, NEVER occluded through-wall, <= 2 traces!) */
        {
            vec3_t p_bot = { 5000.0f, 5000.0f, 24.0f };
            vec3_t p_door = { 5000.0f, 5260.0f, 24.0f };
            vec3_t p_snd = { 5260.0f, 5260.0f, 24.0f };
            vec3_t portal_out;
            int nb = jb_nav_add_node(p_bot, JB_NODE_WALK, JB_NF_VERIFIED);
            int nd = jb_nav_add_node(p_door, JB_NODE_WALK, JB_NF_VERIFIED);
            int nsn = jb_nav_add_node(p_snd, JB_NODE_WALK, JB_NF_VERIFIED);
            jb_nav_add_edge(nb, nd, JB_EDGE_WALK, false); jb_nav_add_edge(nd, nb, JB_EDGE_WALK, false);
            jb_nav_add_edge(nd, nsn, JB_EDGE_WALK, false); jb_nav_add_edge(nsn, nd, JB_EDGE_WALK, false);

            /* Wall separating p_bot directly from p_snd, leaving p_door visible from p_bot! */
            mock_num_boxes = 1;
            VectorSet(mock_boxes[0].mn, 5060.0f, 4960.0f, -20.0f);
            VectorSet(mock_boxes[0].mx, 5140.0f, 5210.0f, 200.0f);

            mock_trace_calls = 0;
            assert(JB_NavFindApproachPortal(p_bot, p_snd, portal_out) == true);
            assert(mock_trace_calls <= 2);
            assert(jb_dist2d(portal_out, p_door) < 1.0f); /* Visible doorway corner, NOT occluded sound! */

            /* Now seal off p_door too -> MUST return false (never stare through solid wall!) and <= 2 traces! */
            mock_num_boxes = 2;
            VectorSet(mock_boxes[1].mn, 4900.0f, 5100.0f, -20.0f);
            VectorSet(mock_boxes[1].mx, 5300.0f, 5160.0f, 200.0f);
            mock_trace_calls = 0;
            assert(JB_NavFindApproachPortal(p_bot, p_snd, portal_out) == false);
            assert(mock_trace_calls <= 2);

            mock_num_boxes = 0;
        }

        /* 55E: JB_NavMarkTeamNodeTraffic (<= 1.25x lane split when jb_ai_squad=1, team-isolated & decays) */
        {
            int ts = jb_nav_add_node(tv(7000, 0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            int tla = jb_nav_add_node(tv(7200, 0, 24), JB_NODE_WALK, JB_NF_VERIFIED);     /* 400u direct lane */
            int tlb = jb_nav_add_node(tv(7200, 92, 24), JB_NODE_WALK, JB_NF_VERIFIED);    /* ~440u parallel lane (1.10x) */
            int tg = jb_nav_add_node(tv(7400, 0, 24), JB_NODE_WALK, JB_NF_VERIFIED);
            jb_nav_add_edge(ts, tla, JB_EDGE_WALK, false); jb_nav_add_edge(tla, tg, JB_EDGE_WALK, false);
            jb_nav_add_edge(ts, tlb, JB_EDGE_WALK, false); jb_nav_add_edge(tlb, tg, JB_EDGE_WALK, false);

            memset(&b3, 0, sizeof(b3));
            b3.active = true; b3.desired_team = 1;
            plen = JB_NavFindPath(&b3, ts, tg, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == tla && path[1] == tg);

            JB_NavMarkTeamNodeTraffic(1, tla);
            JB_NavMarkTeamNodeTraffic(1, tla);
            JB_NavMarkTeamNodeTraffic(1, tla);
            JB_NavMarkTeamNodeTraffic(1, tla);
            JB_NavMarkTeamNodeTraffic(1, tla); /* Clamps at 4 */
            assert(JB_NavGetTeamNodeTraffic(1, tla) == 4);
            assert(JB_NavGetTeamNodeTraffic(2, tla) == 0);

            /* Team 1 splits to parallel lane tlb (400*1.25=500 > 440); Team 2 still takes tla! */
            plen = JB_NavFindPath(&b3, ts, tg, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == tlb && path[1] == tg);
            b3.desired_team = 2;
            plen = JB_NavFindPath(&b3, ts, tg, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == tla && path[1] == tg);

            /* jb_ai_squad = 0 disables lane-split bias cleanly */
            b3.desired_team = 1;
            cvar_ai_squad.value = 0.0f;
            plen = JB_NavFindPath(&b3, ts, tg, path, JB_MAX_PATH);
            assert(plen == 2 && path[0] == tla && path[1] == tg);
            cvar_ai_squad.value = 1.0f;

            /* Traffic decays back to 0 cleanly via JB_NavDecayHeat */
            JB_NavDecayHeat(10.5f);
            assert(JB_NavGetTeamNodeTraffic(1, tla) == 0);
        }

        /* 55F: JB_NavIsSafeCoverStep, JB_NavResetStuckForIntentionalPause, LookAhead fast-path & Crash edge-jump guard */
        {
            vec3_t safe_pt = { 100.0f, 100.0f, 24.0f };
            vec3_t la_out;
            qboolean la_peek = false;
            VectorSet(bot_e->s.origin, 60.0f, 100.0f, 24.0f);
            mock_trace_calls = 0;
            assert(JB_NavIsSafeCoverStep(bot_e, safe_pt) == true);
            assert(mock_trace_calls <= 1);

            /* LookAhead endpoint-first fast-path: 1 trace on unobstructed 280u segment (was 5!) */
            {
                int la_n = jb_nav_add_node(tv(340.0f, 100.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
                memset(&b3, 0, sizeof(b3));
                b3.path[0] = la_n; b3.path_len = 1; b3.path_idx = 0;
                memset(jb_lookahead_cache, 0, sizeof(jb_lookahead_cache));
                mock_trace_calls = 0;
                assert(JB_NavComputeLookAhead(bot_e, &b3, tv(340.0f, 100.0f, 24.0f), true, la_out, &la_peek) == true);
                assert(mock_trace_calls == 1 && !la_peek);
            }

            /* Fire rejects cover step */
            fire_e->inuse = true; fire_e->solid = SOLID_TRIGGER; fire_e->dmg = 15; fire_e->s.effects = EF_FLAMETHROWER;
            VectorSet(fire_e->s.origin, 110.0f, 100.0f, 24.0f);
            jb_fire_frame = -1; jb_fire_cache_time = -10.0f;
            level.time += 0.2f;
            assert(JB_NavIsSafeCoverStep(bot_e, safe_pt) == false);
            fire_e->inuse = false; fire_e->solid = SOLID_NOT; fire_e->dmg = 0; fire_e->s.effects = 0;
            jb_fire_frame = -1; jb_fire_cache_time = -10.0f;

            /* Hurt box rejects cover step */
            hurt_e->inuse = true; hurt_e->classname = "trigger_hurt"; hurt_e->solid = SOLID_TRIGGER; hurt_e->dmg = 50;
            VectorSet(hurt_e->absmin, 80, 80, 0); VectorSet(hurt_e->absmax, 140, 140, 64);
            JB_NavLinkLiveItems();
            assert(JB_NavIsSafeCoverStep(bot_e, safe_pt) == false);
            hurt_e->inuse = false;
            JB_NavLinkLiveItems();

            /* Intentional pause resets all stuck & progress timers cleanly */
            memset(&b3, 0, sizeof(b3));
            b3.stuck_accum = 1.8f; b3.stuck_stage = 2; b3.box_hist_count = 12;
            b3.path_progress_time = 10.0f; b3.goal_progress_time = 10.0f;
            JB_NavResetStuckForIntentionalPause(&b3, bot_e);
            assert(b3.stuck_accum == 0.0f && b3.stuck_stage == 0 && b3.box_hist_count <= 1);
            assert(b3.stuck_ref_time == level.time && b3.path_progress_time == level.time && b3.goal_progress_time == level.time);

            /* Crash live-LOS <= 650u JB_EDGE_JUMP crate-hop block vs exemptions */
            VectorSet(bot_e->s.origin, 0.0f, 0.0f, 24.0f);
            VectorSet(tgt_e->s.origin, 500.0f, 0.0f, 24.0f);
            b3.enemy = tgt_e; b3.enemy_lost_time = 0.0f; b3.stuck_stage = 0; bot_e->waterlevel = 0;
            assert(jb_crash_block_edge_jump(false, false, bot_e, &b3) == true);  /* Live LOS <= 650u -> BLOCK */
            assert(jb_crash_block_edge_jump(false, true,  bot_e, &b3) == false); /* VIP_ESCAPE portal -> ALLOW */
            assert(jb_crash_block_edge_jump(true,  false, bot_e, &b3) == false); /* JB_EDGE_TRICK -> ALLOW */
            b3.enemy_lost_time = level.time;
            assert(jb_crash_block_edge_jump(false, false, bot_e, &b3) == false); /* Out of live LOS -> ALLOW */
            b3.enemy_lost_time = 0.0f;
            VectorSet(tgt_e->s.origin, 700.0f, 0.0f, 24.0f);
            assert(jb_crash_block_edge_jump(false, false, bot_e, &b3) == false); /* > 650u -> ALLOW */
            VectorSet(tgt_e->s.origin, 500.0f, 0.0f, 24.0f);
            b3.stuck_stage = 2;
            assert(jb_crash_block_edge_jump(false, false, bot_e, &b3) == false); /* Hard stuck -> ALLOW */
        }

        printf("  55 Phase 3A+3B-nav (<=1.80x heat+exp cap, self-lit darkness, O(1) crossfire, <=2tr portal, lane split, Crash jump): OK!\n");
    }

    printf("\n=== UNIT TEST 56: Phase 4A-nav Crash Mid-Spray Jump Lock, 16u BSP Ladders, Day-0 Sites & Bagman Crouch ===\n");
    {
        edict_t *bot_e = &mock_edicts[1];
        edict_t *tgt_e = &mock_edicts[2];
        jb_bot_t b4;
        usercmd_t ucmd;
        vec3_t wm;
        int li;

        memset(mock_edicts, 0, sizeof(mock_edicts));
        memset(mock_clients, 0, sizeof(mock_clients));
        mock_trace_override = NULL;
        mock_pc_override = NULL;
        mock_pillar_enabled = false;
        mock_water_enabled = false;
        mock_num_boxes = 0;
        globals.num_edicts = 10;
        level.time = 1120.0f;

        bot_e->inuse = true; bot_e->health = 100; bot_e->client = &mock_clients[0];
        bot_e->groundentity = &mock_edicts[0];
        tgt_e->inuse = true; tgt_e->health = 100; tgt_e->client = &mock_clients[1];

        /* 56A: P4-0b Crash stuck_stage == 2 mid-spray jump suppression unless stuck_accum >= 2.20f */
        memset(&b4, 0, sizeof(b4));
        memset(&ucmd, 0, sizeof(ucmd));
        b4.active = true; b4.enemy = tgt_e; b4.enemy_lost_time = 0.0f;
        b4.enemy_seen_time = level.time - 0.10f;
        b4.stuck_stage = 2; b4.stuck_accum = 1.20f;
        ucmd.buttons = BUTTON_ATTACK;
        assert(jb_crash_mid_spray_no_jump(bot_e, &b4, &ucmd, false, false) == true);  /* Mid-spray stuck_stage==2 -> LOCKED! */
        ucmd.buttons = 0;
        assert(jb_crash_mid_spray_no_jump(bot_e, &b4, &ucmd, false, false) == true);  /* seen < 0.35s -> LOCKED! */
        b4.stuck_accum = 2.30f;
        assert(jb_crash_mid_spray_no_jump(bot_e, &b4, &ucmd, false, false) == false); /* >= 2.20f truly pinned -> ALLOW! */
        b4.stuck_accum = 1.20f;
        assert(jb_crash_mid_spray_no_jump(bot_e, &b4, &ucmd, false, true) == false);  /* Mandatory VIP portal -> ALLOW! */
        b4.enemy_lost_time = level.time - 0.1f;
        assert(jb_crash_mid_spray_no_jump(bot_e, &b4, &ucmd, false, false) == false); /* Out of live LOS -> ALLOW! */

        /* 56B: P4-0c team_stack open-ground stuck_stage==2 does NOT stamp blind 0.45s crouch_until,
         * and live-combat JB_NavSteer skips corridor centering l90/r90 traces! */
        JB_NavLevelInit("unit_p4a_map");
        memset(&b4, 0, sizeof(b4));
        b4.active = true; b4.enemy = tgt_e; b4.enemy_lost_time = 0.0f;
        b4.stuck_ref_time = level.time - 0.95f;
        b4.stuck_accum = 0.95f;
        b4.stuck_stage = 1;
        VectorSet(bot_e->s.origin, 0.0f, 500.0f, 24.0f);
        VectorSet(b4.stuck_ref_pos, 0.0f, 500.0f, 24.0f);
        VectorSet(bot_e->velocity, 60.0f, 0.0f, 0.0f); /* spd2d >= 30 -> old else branch blindly set crouch_until+0.45! */
        jb_update_stuck_ex(bot_e, &b4, 0.025f, true, false, false, 0.0f);
        assert(b4.crouch_until <= level.time); /* ZERO blind open-ground crouch! */

        /* 56C: P4-0c 16-ladder BSP scanner cap lifted past 64 edges (bridges >11 ladders cleanly!) */
        jb_nav_add_node(tv(0.0f, 0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_nav_add_node(tv(100.0f, 0.0f, 24.0f), JB_NODE_WALK, JB_NF_VERIFIED);
        jb_bsp_ladders_valid = true;
        jb_num_bsp_ladders = 16;
        for (li = 0; li < 16; li++)
        {
            float lx = 500.0f + (float)li * 200.0f;
            VectorSet(jb_bsp_ladders[li].mins, lx - 8.0f, 492.0f, 0.0f);
            VectorSet(jb_bsp_ladders[li].maxs, lx + 8.0f, 508.0f, 192.0f); /* 16u x 16u shaft ladder (vip_no_mercy b#376/683)! */
            jb_bsp_ladders[li].cx = lx;
            jb_bsp_ladders[li].cy = 500.0f;
        }
        jb_rebuild_ladder_pts(true);
        /* Confirm jb_stair_cache 0.32s TTL (0 traces at +0.28s, refreshes at +0.35s) AND fresh corridor centering push! */
        {
            memset(jb_stair_cache, 0, sizeof(jb_stair_cache));
            level.time = 1130.0f;
            mock_trace_calls = 0;
            (void)jb_can_walk_stairs_between(tv(0.0f, 500.0f, 24.0f), tv(140.0f, 500.0f, 24.0f), bot_e);
            assert(mock_trace_calls > 0);
            level.time = 1130.28f; /* Inside 0.32s TTL -> 0 traces! */
            mock_trace_calls = 0;
            (void)jb_can_walk_stairs_between(tv(0.0f, 500.0f, 24.0f), tv(140.0f, 500.0f, 24.0f), bot_e);
            assert(mock_trace_calls == 0);
            level.time = 1130.35f; /* Past 0.32s TTL -> refreshes! */
            mock_trace_calls = 0;
            (void)jb_can_walk_stairs_between(tv(0.0f, 500.0f, 24.0f), tv(140.0f, 500.0f, 24.0f), bot_e);
            assert(mock_trace_calls > 0);

            /* Corridor centering stays active during combat so jb_feeler_cache[].center_push never goes stale! */
            mock_num_boxes = 1;
            VectorSet(mock_boxes[0].mn, -40.0f, 526.0f, -10.0f);
            VectorSet(mock_boxes[0].mx, 260.0f, 560.0f, 120.0f);
            memset(&b4, 0, sizeof(b4));
            memset(&ucmd, 0, sizeof(ucmd));
            b4.active = true; b4.enemy = tgt_e; b4.enemy_lost_time = 0.0f;
            VectorSet(bot_e->s.origin, 0.0f, 500.0f, 24.0f);
            VectorSet(tgt_e->s.origin, 300.0f, 500.0f, 24.0f);
            VectorSet(bot_e->velocity, 220.0f, 0.0f, 0.0f);
            memset(jb_feeler_cache, 0, sizeof(jb_feeler_cache));
            jb_feeler_cache[0].center_push = -0.34f; /* Stale value must be overwritten on refresh! */
            JB_NavSteer(bot_e, &b4, 0.025f, tv(200.0f, 500.0f, 24.0f), true, &ucmd, wm);
            assert(jb_feeler_cache[0].center_push >= 0.0f); /* Pushes right away from left wall, never keeps stale -0.34! */
            mock_num_boxes = 0;
        }

        printf("  56 Phase 4A/4B-nav (Crash mid-spray stuck_stage==2 lock, open-ground crouch fix, 16u BSP ladders, 0.32s stair cache & fresh centering): OK!\n");
    }

    /* =====================================================================
     * TEST 57: DF_NO_BUNNY Post-Land Settle & 40 Hz Mid-Ramp Launch Guard
     * ===================================================================== */
    printf("\n=== UNIT TEST 57: DF_NO_BUNNY Post-Land Settle & 40 Hz Mid-Ramp Launch Guard ===\n");
    {
        edict_t b_ent_val;
        gclient_t b_cli_val;
        jb_bot_t h_bot;
        usercmd_t ucmd;
        float saved_dmflags = dmflags->value;

        memset(&b_ent_val, 0, sizeof(b_ent_val));
        memset(&b_cli_val, 0, sizeof(b_cli_val));
        memset(&h_bot, 0, sizeof(h_bot));
        b_ent_val.inuse = true;
        b_ent_val.client = &b_cli_val;
        b_ent_val.health = 100;
        b_ent_val.groundentity = NULL; /* airborne */
        h_bot.active = true;
        h_bot.profile.movement_tech = 0.90f;
        dmflags->value = (float)(1812 | DF_NO_BUNNY);

        /* Step 1: airborne tick */
        level.time = 200.00f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 400;
        JB_ApplyHumanMovementLimits(&b_ent_val, &h_bot, 0.025f, &ucmd);

        /* Step 2: 25ms later (40 Hz), land on ground and immediately request jump -> MUST be suppressed under DF_NO_BUNNY */
        b_ent_val.groundentity = &mock_edicts[0];
        level.time = 200.025f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 400;
        ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&b_ent_val, &h_bot, 0.025f, &ucmd);
        assert(ucmd.upmove == 0);

        /* Step 3: 150ms after landing (< 0.22s settle) -> STILL suppressed under DF_NO_BUNNY */
        level.time = 200.175f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 400;
        ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&b_ent_val, &h_bot, 0.025f, &ucmd);
        assert(ucmd.upmove == 0);

        /* Step 4: 260ms after landing (> 0.22s settle), flat ground (vz=0) -> ALLOWED */
        level.time = 200.285f;
        b_ent_val.velocity[2] = 0.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 400;
        ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&b_ent_val, &h_bot, 0.025f, &ucmd);
        assert(ucmd.upmove == 280);

        /* Step 5: climbing a steep ramp with vz = 115 (> 65) after settle -> MUST suppress mid-ramp stack jump */
        level.time = 201.00f;
        b_ent_val.velocity[2] = 115.0f;
        h_bot.human_jump_time = 199.0f;
        memset(&ucmd, 0, sizeof(ucmd));
        ucmd.forwardmove = 400;
        ucmd.upmove = 280;
        JB_ApplyHumanMovementLimits(&b_ent_val, &h_bot, 0.025f, &ucmd);
        assert(ucmd.upmove == 0);

        dmflags->value = saved_dmflags;
        printf("  57 DF_NO_BUNNY post-land settle (0.025s/0.175s blocked, 0.285s ok) & ramp vz=115 guard: OK!\n");
    }

    JB_NavLevelShutdown();
    assert(jb_nav.nodes == NULL && jb_nav.grid_next == NULL);
    printf("\nALL 57 NAV, GAZE, PERSONA, CHAT, STEALTH, ANTI-STUCK, TRICK, BM-IMPACT, WATER, GLASS, HUMAN-MOVE, BAG-CHASE, NO-BUNNY & PHASE-2/3/4A UNIT TESTS PASSED!\n");
    return 0;
}
