/*
 * jb_combat.c -- Human-like target acquisition (honest rear stealth + volume-masked
 *                acoustic hearing), persona weapon mastery & switching, realistic
 *                mouse tracking (strafe-reversal lag, flick overshoot, target-switch
 *                settle), stealth-raid fire discipline, grenade banking & evasion,
 *                post-damage cover duck, and firefight crouch-tapping vs crouch-holding.
 */

#include "jb_bot.h"
#include "jb_nav.h"
#include <math.h>
#include <string.h>

extern void JB_SquadNoteVisualContact(edict_t *spotter, edict_t *enemy);

/* Phase 3 cvar gates (file-scoped lazy lookup -> zero LNK2005/LNK2019 in single-TU unit tests!) */
static cvar_t *jb_cb_ai_acoustics = NULL;
static cvar_t *jb_cb_ai_micro     = NULL;
static cvar_t *jb_cb_ai_nade_bank = NULL;
static cvar_t *jb_cb_ai_personas  = NULL;

static qboolean jb_cb_cvar_on(cvar_t **slot, const char *name)
{
    if (!*slot && gi.cvar)
        *slot = gi.cvar((char *)name, "1", 0);
    return (!*slot || (*slot)->value != 0.0f) ? true : false;
}

/* Phase 3 per-bot file-scoped state (zero gclient_s/edict_s/jb_bot_t ABI changes!) */
typedef struct {
    qboolean portal_valid;
    vec3_t   portal_pos;
    vec3_t   heard_pos;
    float    time;
    float    last_portal_trace_time;
    float    loudness;
} jb_acoustic_cue_t;

enum {
    JB_MICRO_ENGAGE = 0,
    JB_MICRO_PEEK_HOLD = 1,
    JB_MICRO_RETREAT_COVER = 2
};

typedef struct {
    int    mode;
    float  state_until;
    float  peek_side;
    float  repeek_cd;
    vec3_t step_pos;
} jb_micro_state_t;

static jb_acoustic_cue_t jb_acoustic_cues[MAX_CLIENTS];
static jb_micro_state_t  jb_micro_states[MAX_CLIENTS];
static float             jb_postkill_until[MAX_CLIENTS];
static float             jb_lc_hold_until[MAX_CLIENTS];
static float             jb_cr_burst_start[MAX_CLIENTS];
static float             jb_sniper_crouch_until[MAX_CLIENTS];
static float             jb_sniper_crouch_cd[MAX_CLIENTS];
static float             jb_lc_cache_time[MAX_CLIENTS];
static int               jb_lc_cache_val[MAX_CLIENTS];
static edict_t          *jb_lc_cache_enemy[MAX_CLIENTS];
static vec3_t            jb_lc_cache_pos[MAX_CLIENTS];
static int               jb_ff_blocked_streak[MAX_CLIENTS];
static float             jb_nade_bank_team_time[3];
static vec3_t            jb_nade_bank_team_pos[3];
static void            (*jb_brain_slot_reset_cb)(int) = NULL;

void JB_CombatRegisterBrainSlotReset(void (*fn)(int))
{
    jb_brain_slot_reset_cb = fn;
}

float JB_UpdateDynamicSkillStep(float cur_mult, float human_kd, float score_diff_norm, float elapsed_sec)
{
    float target = 1.0f;
    float max_step, delta, next_mult;
    if (elapsed_sec <= 0.0f)
        return cur_mult;
    /* Smoothly push target up if humans dominate (kd > 1.35 or big lead), down if bots dominate (kd < 0.72) */
    if (human_kd > 1.35f)
        target += (human_kd - 1.35f) * 0.14f;
    else if (human_kd < 0.72f)
        target -= (0.72f - human_kd) * 0.28f;
    target += score_diff_norm * 0.12f;
    if (target < 0.72f) target = 0.72f;
    if (target > 1.35f) target = 1.35f;

    /* Strict inertia cap: <= +-0.03 per 30s! */
    max_step = 0.03f * (elapsed_sec / 30.0f);
    if (max_step > 0.03f) max_step = 0.03f;
    delta = target - cur_mult;
    if (delta > max_step)  delta = max_step;
    if (delta < -max_step) delta = -max_step;
    next_mult = cur_mult + delta;
    if (next_mult < 0.72f) next_mult = 0.72f;
    if (next_mult > 1.35f) next_mult = 1.35f;
    return next_mult;
}

qboolean JB_CombatRecordAcousticCue(edict_t *bot_ent, jb_bot_t *b, const vec3_t sound_pos, float loudness, float now)
{
    int slot;
    jb_acoustic_cue_t *ac;
    vec3_t portal;
    (void)b;
    if (!jb_cb_cvar_on(&jb_cb_ai_acoustics, "jb_ai_acoustics"))
        return false;
    if (!bot_ent || !sound_pos || !g_edicts)
        return false;
    slot = (int)(bot_ent - g_edicts - 1);
    if (slot < 0 || slot >= MAX_CLIENTS)
        return false;
    ac = &jb_acoustic_cues[slot];
    if (ac->last_portal_trace_time > now)
        ac->last_portal_trace_time = 0.0f;
    /* Phase 4B: Unconditional negative-cache throttle (>= 0.45s) on failed behind-wall portal lookups
     * so repeated gunfire/footstep events never re-trace JB_NavFindApproachPortal every tick! */
    if (!ac->portal_valid && ac->last_portal_trace_time > 0.0f &&
        (now - ac->last_portal_trace_time) < 0.45f)
        return false;
    /* Positive-cache throttle (>= 0.45s) to stay strictly under trace/CPU budget */
    if (ac->portal_valid && (now - ac->last_portal_trace_time) < 0.45f &&
        VectorDistance(ac->heard_pos, (vec_t *)sound_pos) < 112.0f)
    {
        ac->time = now;
        if (loudness > ac->loudness) ac->loudness = loudness;
        return true;
    }
    ac->last_portal_trace_time = now;
    VectorCopy(sound_pos, ac->heard_pos);
    ac->time = now;
    ac->loudness = loudness;
    /* Fair doorway/corner portal ONLY (<= 2 traces, ZERO through-wall gazing!) */
    if (JB_NavFindApproachPortal(bot_ent->s.origin, sound_pos, portal))
    {
        VectorCopy(portal, ac->portal_pos);
        ac->portal_valid = true;
        return true;
    }
    else
    {
        ac->portal_valid = false;
        return false;
    }
}

qboolean JB_CombatGetAcousticPortal(int slot, vec3_t out_pos, float *out_age)
{
    jb_acoustic_cue_t *ac;
    float age;
    if (!jb_cb_cvar_on(&jb_cb_ai_acoustics, "jb_ai_acoustics"))
        return false;
    if (slot < 0 || slot >= MAX_CLIENTS)
        return false;
    ac = &jb_acoustic_cues[slot];
    if (!ac->portal_valid || ac->time <= 0.0f)
        return false;
    age = level.time - ac->time;
    if (age < 0.0f || age > 3.5f)
        return false;
    if (out_pos) VectorCopy(ac->portal_pos, out_pos);
    if (out_age) *out_age = age;
    return true;
}

void JB_CombatNoteEnemyKilled(edict_t *attacker, jb_bot_t *ba, edict_t *victim)
{
    int slot;
    if (!attacker || !ba || !victim || !g_edicts)
        return;
    slot = (int)(attacker - g_edicts - 1);
    if (slot < 0 || slot >= MAX_CLIENTS)
        return;
    /* Natural human post-kill automatic trigger-release follow-through (Phase 4A: 0.28-0.40s Crash auto, 0.22-0.32s KPX)! */
    if (attacker->client && attacker->client->pers.weapon && attacker->client->pers.weapon->pickup_name)
    {
        const char *wn = attacker->client->pers.weapon->pickup_name;
        if (!strcmp(wn, "m4a1") || !strcmp(wn, "dragunov") || !strcmp(wn, "mp5") || !strcmp(wn, "uzi"))
        {
            jb_postkill_until[slot] = level.time + 0.28f + random() * 0.12f;
        }
        else if (!strcmp(wn, "Heavy machinegun") || !strcmp(wn, "Tommygun"))
        {
            jb_postkill_until[slot] = level.time + 0.22f + random() * 0.10f;
        }
    }
}

/* Phase 3C: Strictly wall-clock dt-invariant stillness pause scheduler (10 Hz == 40 Hz parity!).
 * Always advances *cd by >= 2.5s when safe_ok is false so 40 Hz never spams JB_NavIsSafeCoverStep! */
qboolean JB_StepStillPauseTimer(float *until, float *cd, float now, qboolean safe_ok, qboolean typing_soon)
{
    if (!until || !cd)
        return false;
    if (*until > now + 5.0f)
        *until = 0.0f;
    if (now < *until)
        return true;
    if (*cd <= 0.0f || *cd > now + 60.0f)
    {
        *cd = now + 15.0f + random() * 14.0f;
        return false;
    }
    if (now >= *cd)
    {
        if (safe_ok)
        {
            float dur = typing_soon ? (0.45f + random() * 0.30f) : (0.50f + random() * 0.45f);
            *until = now + dur;
            *cd = *until + 18.0f + random() * 16.0f;
            return true;
        }
        *cd = now + 2.5f;
    }
    return false;
}

/* Phase 3C: Bagman/Xmas persona bank_target with strict >= 0.85x floor ([0.85, 1.35] * $140 = [$119, $189]) */
float JB_BotComputeBankTarget(const jb_persona_t *prof)
{
    float caution = prof ? prof->bm_carrier_caution : 0.65f;
    float cdrive  = prof ? prof->bm_cash_drive : 0.50f;
    float mult;
    if (caution < 0.0f) caution = 0.0f;
    if (caution > 1.0f) caution = 1.0f;
    if (cdrive < 0.0f)  cdrive = 0.0f;
    if (cdrive > 1.0f)  cdrive = 1.0f;
    mult = 0.85f + (1.0f - caution) * 0.35f + cdrive * 0.15f;
    if (mult < 0.85f) mult = 0.85f;
    if (mult > 1.35f) mult = 1.35f;
    return 140.0f * mult;
}

#ifndef JB_PI
#define JB_PI 3.14159265358979323846f
#endif

static float jb_prob_per_tick(float p_at_10hz, float dt)
{
    float rate;
    if (p_at_10hz <= 0.0f || dt <= 0.0f)
        return 0.0f;
    if (p_at_10hz >= 0.9999f)
        return 1.0f;
    if (dt > 0.25f)
        dt = 0.25f;
    rate = -logf(1.0f - p_at_10hz) * 10.0f;
    return 1.0f - expf(-rate * dt);
}

/* O(1) per-level gitem_t* & max-clip cache (eliminates 10.4% SELF CPU Q_strcasecmp + FindItem!) */
#define JB_ICACHE_MAX 32
typedef struct {
    const char *key;
    gitem_t    *item;
} jb_icache_entry_t;

static jb_icache_entry_t jb_combat_icache[JB_ICACHE_MAX];
static int               jb_combat_icache_count = 0;
static const char       *jb_combat_icache_fp1 = NULL;
static const char       *jb_combat_icache_fp2 = NULL;
static float             jb_combat_icache_xmas = -1.0f;

static gitem_t *jb_combat_find_item(const char *name)
{
    int i;
    float cur_xmas = 0.0f;
    if (!name || !name[0])
        return NULL;
#ifndef JB_MOD_CRASH
    if (sv_xmas) cur_xmas = sv_xmas->value;
#endif
    if (jb_combat_icache_fp1 != itemlist[1].pickup_name ||
        jb_combat_icache_fp2 != itemlist[2].pickup_name ||
        jb_combat_icache_xmas != cur_xmas)
    {
        jb_combat_icache_count = 0;
        jb_combat_icache_fp1 = itemlist[1].pickup_name;
        jb_combat_icache_fp2 = itemlist[2].pickup_name;
        jb_combat_icache_xmas = cur_xmas;
    }
    for (i = 0; i < jb_combat_icache_count; i++)
    {
        if (jb_combat_icache[i].key == name)
            return jb_combat_icache[i].item;
    }
    /* Defensive cache-miss dedup: never waste a slot on distinct pointers with identical text */
    for (i = 0; i < jb_combat_icache_count; i++)
    {
        if (jb_combat_icache[i].key && !Q_stricmp(jb_combat_icache[i].key, name))
            return jb_combat_icache[i].item;
    }
    {
        gitem_t *it = FindItem((char *)name);
        if (jb_combat_icache_count < JB_ICACHE_MAX)
        {
            jb_combat_icache[jb_combat_icache_count].key = name;
            jb_combat_icache[jb_combat_icache_count].item = it;
            jb_combat_icache_count++;
        }
        return it;
    }
}

static qboolean jb_is_xmas(void)
{
#ifndef JB_MOD_CRASH
    return (sv_xmas && sv_xmas->value != 0.0f) ? true : false;
#else
    return false;
#endif
}

static int jb_client_slot(const edict_t *ent)
{
    int i, mc;
    if (!ent || !g_edicts)
        return -1;
    mc = maxclients ? (int)maxclients->value : MAX_CLIENTS;
    if (mc > MAX_CLIENTS) mc = MAX_CLIENTS;
    for (i = 0; i < mc; i++)
    {
        if (g_edicts + 1 + i == ent)
            return i;
    }
    return -1;
}

/* Shared throttled projectile cache (replaces per-bot full globals.num_edicts scans!) */
#define JB_MAX_CACHED_PROJS 32
static edict_t *jb_proj_ents[JB_MAX_CACHED_PROJS];
static int      jb_proj_count = 0;
static float    jb_proj_cache_time = -1.0f;
static edict_t *jb_proj_cache_base = NULL;

static void jb_refresh_proj_cache(void)
{
    int i, start;
    if (jb_proj_cache_base == g_edicts &&
        jb_proj_cache_time >= 0.0f &&
        level.time >= jb_proj_cache_time &&
        (level.time - jb_proj_cache_time) < 0.075f)
        return;

    jb_proj_cache_base = g_edicts;
    jb_proj_cache_time = level.time;
    jb_proj_count = 0;

    if (!g_edicts)
        return;

    start = maxclients ? (int)maxclients->value + 1 : 1;
    for (i = start; i < globals.num_edicts && jb_proj_count < JB_MAX_CACHED_PROJS; i++)
    {
        edict_t *e = &g_edicts[i];
        if (!e->inuse || !e->classname)
            continue;
        if (!strcmp(e->classname, "grenade") ||
            !strcmp(e->classname, "hgrenade") ||
            !strcmp(e->classname, "molotov") ||
            !strcmp(e->classname, "concussion") ||
            !strcmp(e->classname, "rocket"))
        {
            jb_proj_ents[jb_proj_count++] = e;
        }
    }
}

static qboolean jb_combat_is_bagman(void)
{
    if (JB_MOD_IS_CRASH())
        return false;
    if (!teamplay || teamplay->value <= 0)
        return false;
    if ((int)teamplay->value == TM_GANGBANG)
        return false;
    return (jb_nav.has_safe[1] || jb_nav.has_safe[2]) ? true : false;
}

static qboolean jb_is_enemy(const edict_t *self, const edict_t *other)
{
    if (!self || !other || self == other)
        return false;
    if (!JB_ModIsPlayerAlive(other))
        return false;
    if (other->svflags & SVF_NOCLIENT)
        return false;
    if (!JB_IsBot(other) && !JB_BehavEnabled(JB_BEHAV_TARGET_HUMANS))
        return false;
    if (teamplay && teamplay->value && self->client->pers.team == other->client->pers.team)
        return false;
    return true;
}

#define JB_LOS_CACHE_SLOTS 64
#define JB_LOS_CACHE_WAYS  4

typedef struct {
    edict_t *base;
    edict_t *other;
    float    time;
    vec3_t   self_pos;
    vec3_t   other_pos;
    float    z_off;
    byte     self_duck;
    byte     other_duck;
    byte     other_water;
    byte     visible;
} jb_los_pair_cache_t;

static jb_los_pair_cache_t jb_los_pair_cache[JB_LOS_CACHE_SLOTS][JB_LOS_CACHE_WAYS];

static qboolean jb_find_visible_target_z_ex(edict_t *self, edict_t *other, float *out_z_off, qboolean is_active_enemy)
{
    vec3_t start, end;
    float probes[4];
    int i, num_probes = 0;
    int sslot = -1, oslot = -1;
    byte sduck, oduck, owater;
    qboolean ducked, vis = false;
    float found_z = 12.0f;
    float cache_ttl = is_active_enemy ? 0.045f : 0.075f;
    float cache_d2 = is_active_enemy ? 144.0f : 256.0f;
    jb_los_pair_cache_t *c = NULL;
    qboolean have_hint_z = false;
    float hint_z = 18.0f;

    sduck = (self->client && (self->client->ps.pmove.pm_flags & PMF_DUCKED)) ? 1 : 0;
    ducked = (other->client && (other->client->ps.pmove.pm_flags & PMF_DUCKED)) ? true : false;
    oduck = ducked ? 1 : 0;
    owater = (other->waterlevel >= 3) ? 1 : 0;

    /* Pair-LOS cache: 0.075s / 16u for non-active candidates; 0.045s (<2 40Hz ticks) / 12u + last-z-first hint
     * for active b->enemy (cuts 40-65 tr/t on open PVS maps + eliminates duplicate same-tick UpdateTarget/AimAndFire traces!) */
    sslot = jb_client_slot(self);
    oslot = jb_client_slot(other);
    if (sslot >= 0 && sslot < JB_LOS_CACHE_SLOTS && oslot >= 0)
    {
        c = &jb_los_pair_cache[sslot][oslot & (JB_LOS_CACHE_WAYS - 1)];
        if (c->base == g_edicts && c->other == other &&
            level.time > 0.0f && level.time >= c->time &&
            c->self_duck == sduck && c->other_duck == oduck && c->other_water == owater)
        {
            if (c->visible)
            {
                have_hint_z = true;
                hint_z = c->z_off;
            }
            if ((level.time - c->time) < cache_ttl)
            {
                vec3_t ds, doff;
                VectorSubtract(self->s.origin, c->self_pos, ds);
                VectorSubtract(other->s.origin, c->other_pos, doff);
                if (DotProduct(ds, ds) <= cache_d2 && DotProduct(doff, doff) <= cache_d2)
                {
                    if (out_z_off && c->visible)
                        *out_z_off = c->z_off;
                    return c->visible ? true : false;
                }
            }
        }
    }

    VectorCopy(self->s.origin, start);
    start[2] += (self->viewheight > 4) ? (float)self->viewheight : 18.0f;

    if (have_hint_z)
        probes[num_probes++] = hint_z;

    if (other->waterlevel >= 3)
    {
        float wz = (other->viewheight > 4) ? (float)other->viewheight : 18.0f;
        if (!have_hint_z || fabsf(wz - hint_z) > 1.0f) probes[num_probes++] = wz;
        if (!have_hint_z || fabsf(8.0f - hint_z) > 1.0f) probes[num_probes++] = 8.0f;
    }
    else if (ducked)
    {
        /* Crouched target (e.g. Crash bomb defuser/planter: maxs[2]=24, viewheight<=16):
         * probe crouched chest (+8), crouched crown (+15), and crouched torso (0) so low crates/props
         * blocking standing chest height (+18) never blind bots to a crouched defuser! */
        if (!have_hint_z || fabsf(8.0f - hint_z) > 1.0f)  probes[num_probes++] = 8.0f;
        if (!have_hint_z || fabsf(15.0f - hint_z) > 1.0f) probes[num_probes++] = 15.0f;
        if (!have_hint_z || fabsf(0.0f - hint_z) > 1.0f)  probes[num_probes++] = 0.0f;
    }
    else
    {
        float head_z = (other->viewheight > 4) ? (float)other->viewheight : 22.0f;
        if (!have_hint_z || fabsf(18.0f - hint_z) > 1.0f) probes[num_probes++] = 18.0f;
        if (head_z > 19.0f && (!have_hint_z || fabsf(head_z - hint_z) > 1.0f))
            probes[num_probes++] = head_z;
        if (!have_hint_z || fabsf(6.0f - hint_z) > 1.0f)  probes[num_probes++] = 6.0f;
    }

    VectorCopy(other->s.origin, end);
    end[2] += probes[0];
    if (gi.inPVS(start, end))
    {
        for (i = 0; i < num_probes; i++)
        {
            VectorCopy(other->s.origin, end);
            end[2] += probes[i];
            if (JB_NavHasVisionLOS(start, end, self, other))
            {
                found_z = probes[i];
                vis = true;
                break;
            }
        }
    }

    if (c)
    {
        c->base = g_edicts;
        c->other = other;
        c->time = level.time;
        VectorCopy(self->s.origin, c->self_pos);
        VectorCopy(other->s.origin, c->other_pos);
        c->z_off = found_z;
        c->self_duck = sduck;
        c->other_duck = oduck;
        c->other_water = owater;
        c->visible = vis ? 1 : 0;
    }

    if (vis && out_z_off)
        *out_z_off = found_z;
    return vis;
}

static qboolean jb_find_visible_target_z(edict_t *self, edict_t *other, float *out_z_off)
{
    return jb_find_visible_target_z_ex(self, other, out_z_off, true);
}

static qboolean jb_can_see_cand(edict_t *self, jb_bot_t *b, edict_t *other)
{
    /* Active enemy uses tight 0.045s / 12u cache + last-z-first; non-active candidates use 0.075s / 16u cache! */
    qboolean is_active = (b && other == b->enemy) ? true : false;
    return jb_find_visible_target_z_ex(self, other, NULL, is_active);
}

static qboolean jb_can_see(edict_t *self, edict_t *other)
{
    return jb_find_visible_target_z_ex(self, other, NULL, true);
}

/* Return true iff EVERY MASK_SHOT sightline from self eye to enemy is blocked by unbreakable
 * worldspawn/static CONTENTS_WINDOW glass (takedamage == DAMAGE_NO), while breakable func_explosive
 * windows (takedamage != DAMAGE_NO) and peeking body parts still return false! */
qboolean JB_CombatShotBlockedByWorldGlass(const edict_t *self, const edict_t *enemy)
{
    vec3_t start, end;
    float probes[3];
    int i, num_probes = 0;
    qboolean ducked, hit_unbreakable_glass = false;

    if (!self || !enemy || !gi.trace)
        return false;

    VectorCopy(self->s.origin, start);
    start[2] += (self->viewheight > 4) ? (float)self->viewheight : 18.0f;

    ducked = (enemy->client && (enemy->client->ps.pmove.pm_flags & PMF_DUCKED)) ? true : false;
    if (enemy->waterlevel >= 3)
    {
        probes[num_probes++] = (enemy->viewheight > 4) ? (float)enemy->viewheight : 18.0f;
        probes[num_probes++] = 8.0f;
    }
    else if (ducked)
    {
        probes[num_probes++] = 8.0f;
        probes[num_probes++] = 15.0f;
        probes[num_probes++] = 0.0f;
    }
    else
    {
        float head_z = (enemy->viewheight > 4) ? (float)enemy->viewheight : 22.0f;
        probes[num_probes++] = 18.0f;
        if (head_z > 19.0f)
            probes[num_probes++] = head_z;
        probes[num_probes++] = 6.0f;
    }

    for (i = 0; i < num_probes; i++)
    {
        trace_t tr;
        VectorCopy(enemy->s.origin, end);
        end[2] += probes[i];
        tr = gi.trace(start, vec3_origin, vec3_origin, end, (edict_t *)self, MASK_SHOT);
        if (tr.ent == enemy || tr.fraction >= 0.98f)
            return false;
        if (tr.fraction < 0.98f && (tr.contents & CONTENTS_WINDOW) &&
            (!tr.ent || tr.ent->takedamage == DAMAGE_NO))
            hit_unbreakable_glass = true;
    }

    return hit_unbreakable_glass;
}

#define JB_GLASS_CACHE_SLOTS 64
#define JB_GLASS_CACHE_WAYS  4

typedef struct {
    edict_t *base;
    edict_t *enemy;
    float    time;
    vec3_t   self_pos;
    vec3_t   enemy_pos;
    byte     enemy_duck;
    byte     blocked;
} jb_glass_pair_cache_t;

static jb_glass_pair_cache_t jb_glass_pair_cache[JB_GLASS_CACHE_SLOTS][JB_GLASS_CACHE_WAYS];

void JB_CombatLevelReset(void)
{
    memset(jb_los_pair_cache, 0, sizeof(jb_los_pair_cache));
    memset(jb_glass_pair_cache, 0, sizeof(jb_glass_pair_cache));
    memset(jb_acoustic_cues, 0, sizeof(jb_acoustic_cues));
    memset(jb_micro_states, 0, sizeof(jb_micro_states));
    memset(jb_postkill_until, 0, sizeof(jb_postkill_until));
    memset(jb_lc_hold_until, 0, sizeof(jb_lc_hold_until));
    memset(jb_cr_burst_start, 0, sizeof(jb_cr_burst_start));
    memset(jb_sniper_crouch_until, 0, sizeof(jb_sniper_crouch_until));
    memset(jb_sniper_crouch_cd, 0, sizeof(jb_sniper_crouch_cd));
    memset(jb_lc_cache_time, 0, sizeof(jb_lc_cache_time));
    memset(jb_lc_cache_val, 0, sizeof(jb_lc_cache_val));
    memset(jb_lc_cache_enemy, 0, sizeof(jb_lc_cache_enemy));
    memset(jb_lc_cache_pos, 0, sizeof(jb_lc_cache_pos));
    memset(jb_ff_blocked_streak, 0, sizeof(jb_ff_blocked_streak));
    memset(jb_nade_bank_team_time, 0, sizeof(jb_nade_bank_team_time));
    memset(jb_nade_bank_team_pos, 0, sizeof(jb_nade_bank_team_pos));
}

/* Phase 4A P4-0a: Clean per-slot Phase 3 state reset on bot death, respawn, and disconnect! */
void JB_ResetBotPhase3Slot(int slot)
{
    if (slot < 0 || slot >= MAX_CLIENTS)
        return;
    memset(&jb_acoustic_cues[slot], 0, sizeof(jb_acoustic_cues[slot]));
    memset(&jb_micro_states[slot], 0, sizeof(jb_micro_states[slot]));
    jb_postkill_until[slot] = 0.0f;
    jb_lc_hold_until[slot] = 0.0f;
    jb_cr_burst_start[slot] = 0.0f;
    jb_sniper_crouch_until[slot] = 0.0f;
    jb_sniper_crouch_cd[slot] = 0.0f;
    jb_lc_cache_time[slot] = 0.0f;
    jb_lc_cache_val[slot] = 0;
    jb_lc_cache_enemy[slot] = NULL;
    VectorClear(jb_lc_cache_pos[slot]);
    jb_ff_blocked_streak[slot] = 0;
    if (slot < JB_LOS_CACHE_SLOTS)
        memset(jb_los_pair_cache[slot], 0, sizeof(jb_los_pair_cache[slot]));
    if (slot < JB_GLASS_CACHE_SLOTS)
        memset(jb_glass_pair_cache[slot], 0, sizeof(jb_glass_pair_cache[slot]));
    if (jb_brain_slot_reset_cb)
        jb_brain_slot_reset_cb(slot);
}

static void jb_combat_reset_stuck_hold(edict_t *bot_ent, jb_bot_t *b)
{
    if (!bot_ent || !b)
        return;
    VectorCopy(bot_ent->s.origin, b->stuck_ref_pos);
    b->stuck_ref_time = level.time;
    b->stuck_accum = 0.0f;
    b->stuck_stage = 0;
    JB_NavResetBoxTrap(b, bot_ent->s.origin);
}

qboolean JB_CombatShotBlockedByWorldGlassCached(const edict_t *self, jb_bot_t *b, const edict_t *enemy)
{
    qboolean blocked;
    int sslot, eslot;
    byte educk;

    if (!self || !enemy)
        return false;
    if (b && b->glass_cache_enemy == enemy && b->glass_cache_time == level.time)
        return b->glass_cache_blocked;

    educk = (enemy->client && (enemy->client->ps.pmove.pm_flags & PMF_DUCKED)) ? 1 : 0;
    sslot = jb_client_slot(self);
    eslot = jb_client_slot(enemy);
    if (sslot >= 0 && sslot < JB_GLASS_CACHE_SLOTS && eslot >= 0)
    {
        jb_glass_pair_cache_t *c = &jb_glass_pair_cache[sslot][eslot & (JB_GLASS_CACHE_WAYS - 1)];
        if (c->base == g_edicts && c->enemy == enemy &&
            level.time >= c->time && (level.time - c->time) < 0.08f &&
            c->enemy_duck == educk)
        {
            vec3_t ds, de;
            VectorSubtract(self->s.origin, c->self_pos, ds);
            VectorSubtract(enemy->s.origin, c->enemy_pos, de);
            if (DotProduct(ds, ds) <= 256.0f && DotProduct(de, de) <= 256.0f)
            {
                blocked = c->blocked ? true : false;
                if (b)
                {
                    b->glass_cache_enemy = (edict_t *)enemy;
                    b->glass_cache_time = level.time;
                    b->glass_cache_blocked = blocked;
                }
                return blocked;
            }
        }
    }

    blocked = JB_CombatShotBlockedByWorldGlass(self, enemy);
    if (b)
    {
        b->glass_cache_enemy = (edict_t *)enemy;
        b->glass_cache_time = level.time;
        b->glass_cache_blocked = blocked;
    }
    if (sslot >= 0 && sslot < JB_GLASS_CACHE_SLOTS && eslot >= 0)
    {
        jb_glass_pair_cache_t *c = &jb_glass_pair_cache[sslot][eslot & (JB_GLASS_CACHE_WAYS - 1)];
        c->base = g_edicts;
        c->enemy = (edict_t *)enemy;
        c->time = level.time;
        VectorCopy(self->s.origin, c->self_pos);
        VectorCopy(enemy->s.origin, c->enemy_pos);
        c->enemy_duck = educk;
        c->blocked = blocked ? 1 : 0;
    }
    return blocked;
}

static qboolean jb_in_fov(edict_t *self, jb_bot_t *b, vec3_t target_pos, float half_hfov_deg, float half_vfov_deg)
{
    vec3_t eye, targ, dir;
    float target_yaw, dyaw, horiz, target_pitch, cur_pitch, dpitch;
    float eff_vfov = half_vfov_deg;

    VectorCopy(self->s.origin, eye);
    eye[2] += (self->viewheight > 4) ? (float)self->viewheight : 22.0f;
    VectorCopy(target_pos, targ);
    targ[2] += 12.0f;
    VectorSubtract(targ, eye, dir);

    target_yaw = vectoyaw(dir);
    dyaw = fabsf(JB_AngleDiff(target_yaw, b->cur_angles[YAW]));
    if (dyaw > half_hfov_deg)
        return false;

    /* Enforce realistic vertical FOV relative to the bot's CURRENT actual view pitch!
     * Walking into a room looking horizontally (pitch ~0) MUST NOT auto-spot silent enemies
     * perched steeply overhead on streetlamps/rafters unless the bot looks up, hears them,
     * takes damage, or has recent combat memory! */
    horiz = sqrtf(dir[0] * dir[0] + dir[1] * dir[1]);
    target_pitch = (horiz > 1.0f || fabsf(dir[2]) > 1.0f) ? (-atan2f(dir[2], horiz) * (180.0f / JB_PI)) : 0.0f;
    cur_pitch = JB_AngleDiff(b->cur_angles[PITCH], 0.0f);
    if (dir[2] > 96.0f && cur_pitch > -14.0f && eff_vfov > 26.0f)
        eff_vfov = 26.0f;
    dpitch = fabsf(target_pitch - cur_pitch);
    return (dpitch <= eff_vfov) ? true : false;
}

static int jb_count_alive_players(void)
{
    int i, cnt = 0;
    int mc = maxclients ? (int)maxclients->value : 0;
    if (mc > MAX_CLIENTS) mc = MAX_CLIENTS;
    for (i = 0; i < mc; i++)
    {
        edict_t *e = g_edicts + 1 + i;
        if (JB_ModIsPlayerAlive(e))
            cnt++;
    }
    return cnt;
}

/* =========================================================================
 * Stealth-Raid Fire Discipline (high bm_raid_stealth infiltrates quietly!)
 * ========================================================================= */
qboolean JB_BotShouldStealthHoldFire(const edict_t *bot_ent, const jb_bot_t *b,
                                     const edict_t *enemy, float enemy_dist)
{
    vec3_t efwd, to_me;
    float enemy_facing_dot = 0.0f;

    if (!bot_ent || !b || !enemy || !enemy->client)
        return false;
    if (b->goal_type != JB_GOAL_BM_RAID_SAFE)
        return false;
    if (b->profile.bm_raid_stealth < 0.45f)
        return false;
    /* Always return fire if damaged recently, confronted close, or already right at enemy safe */
    if ((level.time - b->last_hurt_time) <= 1.5f)
        return false;
    if (enemy_dist < 340.0f)
        return false;
    if (VectorDistance((vec_t *)bot_ent->s.origin, (vec_t *)b->goal_pos) < 260.0f)
        return false;

    /* Check if the enemy is actually looking at us */
    {
        vec3_t e_ang;
        VectorCopy(enemy->client->v_angle, e_ang);
        AngleVectors(e_ang, efwd, NULL, NULL);
    }
    VectorSubtract(bot_ent->s.origin, enemy->s.origin, to_me);
    if (VectorLength(to_me) > 4.0f)
    {
        VectorNormalize(to_me);
        enemy_facing_dot = DotProduct(efwd, to_me);
    }
    if (enemy_facing_dot > 0.78f && enemy_dist < 720.0f)
        return false; /* Enemy spotted us — fight back! */

    /* High-stealth raiders (e.g. SaintRat 0.83, MrDamage 0.92, Centurion112 0.61) stay quiet! */
    if (b->profile.bm_raid_stealth >= 0.70f)
        return true;
    return (enemy_dist > 500.0f) ? true : false;
}

/* =========================================================================
 * Target Acquisition: Honest Rear Stealth + Volume-Masked Acoustic Hearing
 *   (No magic 260u rear auto-spot; no artificial front-cone blindness!)
 * ========================================================================= */
void JB_CombatUpdateTarget(edict_t *bot_ent, jb_bot_t *b, float dt)
{
    edict_t *best = NULL;
    edict_t *prev_enemy_at_start = b->enemy;
    float best_score = -1e9f;
    qboolean best_glass_blocked = false;
    float best_dark_pen = 0.0f;
    edict_t *seen_raider_best = NULL;
    float seen_raider_best_sc = -1e9f;
    int i, alive_cnt;
    qboolean saw_current = false;
    qboolean allow_hearing = JB_BehavEnabled(JB_BEHAV_HEARING);
    float listen_sens = 1.0f;
    (void)dt;

    /* Invalidate per-tick world-glass cache at start of target refresh */
    b->glass_cache_enemy = NULL;
    b->glass_cache_time = -1.0f;
    b->glass_cache_blocked = false;

    if (JB_IsExplorePacifist())
    {
        b->enemy = NULL;
        b->enemy_lost_time = 0.0f;
        return;
    }

    /* Validate existing enemy & spotted bag-raider memory */
    if (b->enemy && !jb_is_enemy(bot_ent, b->enemy))
    {
        b->enemy = NULL;
        b->enemy_lost_time = 0.0f;
    }
    if (b->seen_raider_ent &&
        (!jb_is_enemy(bot_ent, b->seen_raider_ent) || b->seen_raider_ent->client->pers.bagcash <= 0))
    {
        b->seen_raider_ent = NULL;
        b->seen_raider_time = 0.0f;
    }

    /* Quiet lobbies / 1v1 scenarios naturally heighten listening attentiveness (~1.5x) */
    alive_cnt = jb_count_alive_players();
    if (alive_cnt <= 3)
        listen_sens = 1.50f;
    else if (alive_cnt <= 5)
        listen_sens = 1.25f;

    for (i = 0; i < (int)maxclients->value; i++)
    {
        edict_t *cand = g_edicts + 1 + i;
        float dist, sc;
        qboolean in_cone, heard_now = false;
        qboolean glass_blocked = false;
        float cand_spd2d, cand_lum, dark_acq_pen = 0.0f;
        qboolean cand_ducked;

        if (!jb_is_enemy(bot_ent, cand))
            continue;

        dist = VectorDistance(bot_ent->s.origin, cand->s.origin);
        if (dist > 1750.0f)
            continue;

        cand_spd2d = sqrtf(cand->velocity[0] * cand->velocity[0] + cand->velocity[1] * cand->velocity[1]);
        cand_ducked = (cand->client->ps.pmove.pm_flags & PMF_DUCKED) ? true : false;

        /* Volume-masked acoustic awareness (gunfire & running footsteps vs live noise floor,
         * with strict SPistol <= 180u / melee <= 140u caps and inPHS + wall-occlusion gating!) */
        if (allow_hearing)
        {
            float src_loud = 0.0f;
            float max_hear_d = 0.0f;
            qboolean is_loud_gun = false;
            if (cand->client->weaponstate == WEAPON_FIRING)
            {
                const char *cwn = (cand->client->pers.weapon && cand->client->pers.weapon->pickup_name)
                    ? cand->client->pers.weapon->pickup_name : "";
                if (!Q_stricmp(cwn, "SPistol"))
                {
                    src_loud = 0.42f;
                    max_hear_d = 180.0f;
                }
                else if (!Q_stricmp(cwn, "Pipe") || !Q_stricmp(cwn, "Crowbar") ||
                         !Q_stricmp(cwn, "bomb") || !Q_stricmp(cwn, "defuse"))
                {
                    src_loud = 0.38f;
                    max_hear_d = 140.0f;
                }
                else
                {
                    src_loud = 0.90f;
                    max_hear_d = 950.0f;
                    is_loud_gun = true;
                }
            }
            else if (!cand_ducked && cand_spd2d >= 150.0f && cand->groundentity)
            {
                /* Running footsteps (only non-crouching >= 150 u/s): audible in quiet corridors / 1v1! */
                src_loud = 0.35f;
                max_hear_d = 460.0f * listen_sens;
                if (max_hear_d > 520.0f) max_hear_d = 520.0f;
            }
            else if ((cand->client->weaponstate == WEAPON_RELOADING ||
                      cand->client->weaponstate == WEAPON_RELOAD_CYCLE) &&
                     jb_cb_cvar_on(&jb_cb_ai_acoustics, "jb_ai_acoustics"))
            {
                /* Fair close-range reload click cue (<= 260u, PHS-gated!) */
                src_loud = 0.36f;
                max_hear_d = 260.0f;
            }
            else if (!cand_ducked && !cand->groundentity && cand->velocity[2] < -160.0f)
            {
                /* Heavy jump landing */
                src_loud = 0.40f;
                max_hear_d = 480.0f * listen_sens;
                if (max_hear_d > 540.0f) max_hear_d = 540.0f;
            }
            /* Crouched / slow-walking players have zero audible footsteps behind FOV! */

            if (src_loud > 0.0f && dist < max_hear_d && JB_InPHS(bot_ent->s.origin, cand->s.origin))
            {
                qboolean same_band = (is_loud_gun ||
                                      (fabsf(cand->s.origin[2] - bot_ent->s.origin[2]) < 140.0f &&
                                       gi.inPVS(bot_ent->s.origin, cand->s.origin))) ? true : false;
                if (same_band)
                {
                    float att = 1.0f - (dist / max_hear_d);
                    float wall_mult = 1.0f;
                    float occ_mult = is_loud_gun ? 0.58f : 0.42f;
                    float raw_loud = src_loud * att * listen_sens;
                    float eff_loud, mask_thr = b->local_noise_level * 0.85f + 0.16f;

                    /* Skip MASK_OPAQUE wall trace when already below threshold unoccluded OR
                     * already above threshold even when occluded (identical acoustics, fewer 40 Hz traces)! */
                    if (raw_loud > mask_thr)
                    {
                        if (!gi.inPVS(bot_ent->s.origin, cand->s.origin))
                        {
                            wall_mult = is_loud_gun ? 0.50f : 0.0f;
                        }
                        else if (raw_loud * occ_mult <= mask_thr && gi.trace)
                        {
                            vec3_t a_eye, c_eye;
                            trace_t atr;
                            VectorCopy(bot_ent->s.origin, a_eye);
                            a_eye[2] += (bot_ent->viewheight > 4) ? (float)bot_ent->viewheight : 18.0f;
                            VectorCopy(cand->s.origin, c_eye);
                            c_eye[2] += 14.0f;
                            atr = gi.trace(a_eye, vec3_origin, vec3_origin, c_eye, bot_ent, MASK_OPAQUE);
                            if (atr.fraction < 0.98f && atr.ent != cand)
                                wall_mult = occ_mult;
                        }
                    }

                    eff_loud = raw_loud * wall_mult;
                    if (eff_loud > mask_thr)
                    {
                        heard_now = true;
                        /* Phase 4A P4-0a: Pure portal-only acoustic threat_pos when jb_ai_acoustics != 0!
                         * Never write raw through-wall cand->s.origin into b->threat_pos when portal_valid == false! */
                        if (jb_cb_cvar_on(&jb_cb_ai_acoustics, "jb_ai_acoustics"))
                        {
                            vec3_t p_out;
                            int aslot = jb_client_slot(bot_ent);
                            if (JB_CombatRecordAcousticCue(bot_ent, b, cand->s.origin, eff_loud, level.time) &&
                                JB_CombatGetAcousticPortal(aslot, p_out, NULL) &&
                                (is_loud_gun || dist < 260.0f) && (level.time - b->threat_time) >= 1.1f)
                            {
                                VectorCopy(p_out, b->threat_pos);
                                b->threat_time = level.time;
                            }
                        }
                        else if ((is_loud_gun || dist < 260.0f) && (level.time - b->threat_time) >= 1.1f)
                        {
                            VectorCopy(cand->s.origin, b->threat_pos);
                            b->threat_time = level.time;
                        }
                    }
                }
            }
        }

        /* Honest 3D perception cone (horizontal + vertical FOV relative to actual current gaze pitch!):
         * bypasses FOV ONLY when heard above noise floor, recently hurt us (after hurt_react_until),
         * current target, or recent combat memory (<4s)! */
        {
            float half_hfov = (dist < 90.0f) ? 95.0f : ((dist < 220.0f) ? 75.0f : 62.0f);
            float half_vfov = (dist < 130.0f && fabsf(cand->s.origin[2] - bot_ent->s.origin[2]) < 72.0f) ? 38.0f : 30.0f;
            in_cone = jb_in_fov(bot_ent, b, cand->s.origin, half_hfov, half_vfov);
        }
        if (!in_cone && !heard_now && cand != b->enemy &&
            !(cand == b->last_seen_enemy && (level.time - b->last_seen_enemy_time) < 4.0f) &&
            !(cand == b->last_attacker && level.time >= b->hurt_react_until && (level.time - b->last_hurt_time) < 2.2f))
        {
            continue;
        }

        /* Phase 3 jb_ai_heatmap: Fair BSP lightmap darkness attenuation via JB_NavComputeDarknessRangeMult
         * (returns 1.0f when jb_ai_heatmap == 0, dist < 160u, lum >= 55, or target is self-lit!). */
        if (!(cand == b->enemy && b->enemy_lost_time <= 0.0f))
        {
            float dark_mult = JB_NavComputeDarknessRangeMult(cand, dist);
            if (dark_mult < 1.0f)
            {
                float max_dark_d = 1750.0f * dark_mult;
                if (cand_ducked || cand_spd2d < 45.0f)
                    max_dark_d *= 0.78f;
                if (dist > max_dark_d && !heard_now)
                    continue;
                dark_acq_pen = (1.0f - dark_mult) * 0.18f;
            }
        }
        (void)cand_lum;

        if (!jb_can_see_cand(bot_ent, b, cand))
            continue;

        if (JB_MOD_IS_CRASH())
            JB_CrashNoteVipSeen(bot_ent, cand);
        JB_SquadNoteVisualContact(bot_ent, cand);

        if (cand == b->enemy)
            saw_current = true;

        glass_blocked = JB_CombatShotBlockedByWorldGlassCached(bot_ent, b, cand);
        sc = 1200.0f - dist;
        if (glass_blocked)
        {
            /* Enemy seen only through unbreakable glass: keep awareness, but ALWAYS prefer any shootable enemy! */
            sc -= 750.0f;
        }
        else if (cand == b->enemy && b->enemy_lost_time <= 0.0f)
        {
            sc += 275.0f; /* Strong target stickiness prevents 2v2 defuser/attacker oscillation! */
        }
        if (cand == b->last_attacker && (level.time - b->last_hurt_time) < 2.0f)
            sc += 260.0f;

        /* Demo-mined Bagman visible bag-carrier focus (visible money bag only; NEVER reads hidden pocket cash!) */
        if (jb_combat_is_bagman())
        {
            float cf = 0.55f + 1.05f * b->profile.bm_carrier_focus;
            if (cand->client->pers.bagcash > 0)
            {
                float rsc = (float)cand->client->pers.bagcash * 2.5f - dist;
                sc += 520.0f * cf;
                if (cand->client->pers.bagcash >= 100)
                    sc += 160.0f;
                if (rsc > seen_raider_best_sc)
                {
                    seen_raider_best_sc = rsc;
                    seen_raider_best = cand;
                }
            }
        }
        /* Phase 2 Crash Squad priority targets (VIP, Bomb Carrier, active defuser, VIP attacker) */
        if (JB_MOD_IS_CRASH())
            sc += JB_CrashGetTargetBonus(bot_ent, b, cand);

        /* Demo-mined personal rivalry target tie-break (non-suicidal +25..+145) */
        {
            float rlift = JB_GetPersonaRivalLift(&b->profile, cand);
            if (rlift > 1.02f)
            {
                float rbonus = (rlift - 1.0f) * 480.0f;
                if (rbonus > 145.0f) rbonus = 145.0f;
                sc += rbonus;
            }
        }

        /* Demo-mined post-respawn revenge focus on last killer (only when visually spotted!) */
        if (cand == b->last_killer_ent && level.time < b->revenge_until)
            sc += 125.0f * b->profile.revenge_drive;

        /* Fair finish bonus: ONLY from damage we personally dealt recently or close-range audible reload (<= 260u inPHS)! */
        if (i < MAX_CLIENTS &&
            b->recent_dmg_dealt[i] >= 55.0f &&
            (level.time - b->recent_dmg_time[i]) < 4.5f)
            sc += 130.0f;
        if ((cand->client->weaponstate == WEAPON_RELOADING || cand->client->weaponstate == WEAPON_RELOAD_CYCLE) &&
            dist <= 260.0f && JB_InPHS(bot_ent->s.origin, cand->s.origin))
            sc += 85.0f * b->profile.aggression;

        if (sc > best_score)
        {
            best_score = sc;
            best = cand;
            best_glass_blocked = glass_blocked;
            best_dark_pen = dark_acq_pen;
        }
    }

    if (seen_raider_best)
    {
        b->seen_raider_ent = seen_raider_best;
        b->seen_raider_time = level.time;
        VectorCopy(seen_raider_best->s.origin, b->seen_raider_pos);
    }

    if (best)
    {
        /* Cache world-glass state for the chosen target for the rest of this tick */
        b->glass_cache_enemy = best;
        b->glass_cache_time = level.time;
        b->glass_cache_blocked = best_glass_blocked;

        if (best != b->enemy)
        {
            qboolean was_in_fight = (prev_enemy_at_start != NULL ||
                                     (b->last_kill_time > 0.0f && (level.time - b->last_kill_time) < 0.85f)) ? true : false;
            qboolean recent_mem = (best == b->last_seen_enemy && (level.time - b->last_seen_enemy_time) < 2.0f) ? true : false;
            float eff_sk = JB_GetPersonaModeSkill(&b->profile, jb_combat_is_bagman()) * b->skill_mult * (jb_skill ? jb_skill->value : 1.0f);
            vec3_t to_e, eye_p, targ_p;
            float snap_dyaw, horiz_e, targ_pitch, cur_pitch, snap_dpitch, acq_d;

            if (eff_sk < 0.25f) eff_sk = 0.25f;

            VectorCopy(bot_ent->s.origin, eye_p);
            eye_p[2] += (bot_ent->viewheight > 4) ? (float)bot_ent->viewheight : 22.0f;
            VectorCopy(best->s.origin, targ_p);
            targ_p[2] += 12.0f;
            VectorSubtract(targ_p, eye_p, to_e);
            snap_dyaw = JB_AngleDiff(vectoyaw(to_e), b->cur_angles[YAW]);
            horiz_e = sqrtf(to_e[0] * to_e[0] + to_e[1] * to_e[1]);
            targ_pitch = (horiz_e > 1.0f || fabsf(to_e[2]) > 1.0f) ? (-atan2f(to_e[2], horiz_e) * (180.0f / JB_PI)) : 0.0f;
            cur_pitch = JB_AngleDiff(b->cur_angles[PITCH], 0.0f);
            snap_dpitch = fabsf(targ_pitch - cur_pitch);

            /* Realistic human post-raycast-LOS reaction latency:
             * Tuned per-mode so DM/VIP vis(mov)->fire lands in 550-720 ms while Crash Bomb
             * stationary spots shoot promptly in 650-850 ms (no 1,488 ms stall, no <125 ms snaps)! */
            {
                qboolean is_cr_bomb_stat = false;
#ifdef JB_MOD_CRASH
                if (level.crash_gametype == BOMB_MAP &&
                    (best->velocity[0] * best->velocity[0] + best->velocity[1] * best->velocity[1]) < 2025.0f &&
                    fabsf(snap_dyaw) < 32.0f)
                    is_cr_bomb_stat = true;
#endif
                /* Restore proven 8dd50cd reaction floors -> 0.0% <125 ms snaps across DM/BM/Xmas/Crash! */
                acq_d = 0.38f / (0.58f + eff_sk * 0.44f);
                if (acq_d < 0.27f) acq_d = 0.27f;
                if (acq_d > 0.44f) acq_d = 0.44f;
                if (fabsf(snap_dyaw) > 25.0f)
                {
                    float yaw_pen = (fabsf(snap_dyaw) - 25.0f) * 0.0014f;
                    if (yaw_pen > 0.08f) yaw_pen = 0.08f;
                    acq_d += yaw_pen;
                }
                if (snap_dpitch > 15.0f)
                {
                    float pitch_pen = (snap_dpitch - 15.0f) * 0.0020f;
                    if (pitch_pen > 0.06f) pitch_pen = 0.06f;
                    acq_d += pitch_pen;
                }
                acq_d += best_dark_pen;
                if (is_cr_bomb_stat)
                    acq_d *= 0.78f;
                else if (was_in_fight && fabsf(snap_dyaw) < 28.0f && snap_dpitch < 18.0f)
                    acq_d *= 0.85f;
                else if (recent_mem && fabsf(snap_dyaw) < 35.0f && snap_dpitch < 20.0f)
                    acq_d *= 0.84f;
                if (acq_d < (is_cr_bomb_stat ? 0.22f : 0.25f)) acq_d = is_cr_bomb_stat ? 0.22f : 0.25f;
                if (acq_d > 0.48f) acq_d = 0.48f;
            }

            b->enemy = best;
            b->enemy_first_seen = level.time;
            b->enemy_acq_delay = acq_d;
            VectorCopy(best->velocity, b->enemy_prev_strafe_vel);

            /* P3-0a: Enforce 0.15-0.22s target-switch settle on ALL mid-fight switches (even < 22 deg
             * 3rd-party crossers in FFA DM / xmas_187_final -> eliminates <125 ms target-switch snaps!) */
            if (was_in_fight)
            {
                float sw = 0.22f - (eff_sk - 0.65f) * 0.06f;
                if (fabsf(snap_dyaw) > 25.0f)
                    sw += 0.02f;
                if (sw < 0.15f) sw = 0.15f;
                if (sw > 0.22f) sw = 0.22f;
                b->target_switch_until = level.time + sw;
            }
            if (fabsf(snap_dyaw) > 42.0f)
            {
                float ov = (2.0f + b->profile.flick_bias * 3.5f) / (0.6f + eff_sk * 0.5f);
                if (ov > 5.5f) ov = 5.5f;
                b->flick_overshoot_yaw = (snap_dyaw > 0.0f) ? ov : -ov;
            }
            else
            {
                b->flick_overshoot_yaw = 0.0f;
            }
        }
        else
        {
            /* Detect enemy strafe-direction reversal -> realistic 0.14..0.24s mouse tracking lag! */
            vec3_t to_e, right_e;
            VectorSubtract(best->s.origin, bot_ent->s.origin, to_e);
            to_e[2] = 0.0f;
            if (VectorLength(to_e) > 32.0f)
            {
                float prev_lat, cur_lat;
                VectorNormalize(to_e);
                VectorSet(right_e, to_e[1], -to_e[0], 0.0f);
                prev_lat = DotProduct(b->enemy_prev_strafe_vel, right_e);
                cur_lat = DotProduct(best->velocity, right_e);
                if ((prev_lat > 85.0f && cur_lat < -85.0f) || (prev_lat < -85.0f && cur_lat > 85.0f))
                {
                    float eff_sk = JB_GetPersonaModeSkill(&b->profile, jb_combat_is_bagman()) * b->skill_mult * (jb_skill ? jb_skill->value : 1.0f);
                    float lag = 0.24f - (eff_sk - 0.65f) * 0.10f;
                    if (lag < 0.12f) lag = 0.12f;
                    if (lag > 0.25f) lag = 0.25f;
                    b->strafe_lag_until = level.time + lag;
                }
                else if (level.time >= b->strafe_lag_until)
                {
                    VectorCopy(best->velocity, b->enemy_prev_strafe_vel);
                }
            }
        }

        /* Phase 3C Fix #1: Occlusion & micro-tactic re-peek visual re-acquisition delay (0.17-0.25s)!
         * Whenever enemy_lost_time transitions > 0 -> 0 after >= 0.14s occlusion (or exiting PEEK_HOLD /
         * RETREAT_COVER back into ENGAGE), NEVER fire on frame 0 (0 ms)! */
        {
            int rslot = jb_client_slot(bot_ent);
            jb_micro_state_t *rms = (rslot >= 0 && rslot < MAX_CLIENTS) ? &jb_micro_states[rslot] : NULL;
            qboolean was_occluded = (best == prev_enemy_at_start && b->enemy_lost_time > 0.0f &&
                                     (level.time - b->enemy_lost_time) >= 0.14f) ? true : false;
            qboolean exiting_micro = (rms && rms->mode != JB_MICRO_ENGAGE) ? true : false;
            if (was_occluded || exiting_micro)
            {
                float re_d = 0.17f + random() * 0.08f;
                if (level.time + re_d > b->target_switch_until)
                    b->target_switch_until = level.time + re_d;
            }
            if (rms)
            {
                rms->mode = JB_MICRO_ENGAGE;
                rms->state_until = 0.0f;
            }
        }

        b->kill_linger_until = 0.0f;
        VectorCopy(best->s.origin, b->enemy_last_pos);
        VectorCopy(best->velocity, b->enemy_last_vel);
        VectorCopy(best->s.origin, b->threat_pos);
        b->threat_time = level.time;
        b->enemy_seen_time = level.time;
        b->enemy_lost_time = 0.0f;
        b->last_seen_enemy = best;
        b->last_seen_enemy_time = level.time;
    }
    else if (b->enemy)
    {
        if (!saw_current)
        {
            float lost_grace = (jb_combat_is_bagman() && b->enemy->client && b->enemy->client->pers.bagcash > 0)
                ? 2.00f : 1.15f;
            if (b->enemy_lost_time <= 0.0f)
                b->enemy_lost_time = level.time;
            if (level.time - b->enemy_lost_time > lost_grace)
            {
                b->enemy = NULL;
                b->enemy_lost_time = 0.0f;
            }
        }
    }
    else if (b->enemy_seen_time > 0.0f && (level.time - b->enemy_seen_time) < 4.5f)
    {
        float cue_time = b->enemy_seen_time + 2.0f;
        if (cue_time > level.time) cue_time = level.time;
        if (cue_time > b->threat_time)
        {
            VectorCopy(b->enemy_last_pos, b->threat_pos);
            b->threat_time = cue_time;
        }
    }
}

/* =========================================================================
 * Persona-Driven Distance-Conditioned Weapon Switching
 * ========================================================================= */
typedef struct {
    int         slot;
    const char  *pickup;
    float       base_dps;
} jb_weap_desc_t;

static const jb_weap_desc_t jb_weap_table[] = {
    { JB_W_HMG,     "Heavy machinegun", 130.0f },
    { JB_W_TOMMY,   "Tommygun",          92.0f },
    { JB_W_SHOTGUN, "Shotgun",           88.0f },
    { JB_W_BAZOOKA, "Bazooka",           96.0f },
    { JB_W_FLAME,   "FlameThrower",      84.0f },
    { JB_W_GRENADE, "Grenade Launcher",  66.0f },
    { JB_W_PISTOL,  "Pistol",            48.0f },
    { JB_W_PIPE,    "Pipe",              22.0f }
};

static int jb_weapon_max_clip(const char *wn)
{
    if (!wn || !wn[0])
        return 0;
    if (!Q_stricmp(wn, "Heavy machinegun")) return 30;
    if (!Q_stricmp(wn, "Tommygun"))         return 50;
    if (!Q_stricmp(wn, "Shotgun"))          return 8;
    if (!Q_stricmp(wn, "Bazooka"))          return 5;
    if (!Q_stricmp(wn, "Grenade Launcher")) return 3;
    if (!Q_stricmp(wn, "Pistol") || !Q_stricmp(wn, "SPistol")) return 10;
    if (!Q_stricmp(wn, "m4a1") || !Q_stricmp(wn, "dragunov"))  return 30;
    if (!Q_stricmp(wn, "mp5") || !Q_stricmp(wn, "uzi"))        return 30;
    if (!Q_stricmp(wn, "awsm") || !Q_stricmp(wn, "msg90"))     return 5;
    if (!Q_stricmp(wn, "desert"))           return 7;
    return 0;
}

static int jb_weapon_max_clip_cached(const gitem_t *w)
{
    static const gitem_t *mc_keys[16];
    static int            mc_vals[16];
    static int            mc_cnt = 0;
    static const char    *mc_fp1 = NULL;
    int i, v;

    if (!w || !w->pickup_name)
        return 0;
    if (mc_fp1 != itemlist[1].pickup_name)
    {
        mc_cnt = 0;
        mc_fp1 = itemlist[1].pickup_name;
    }
    for (i = 0; i < mc_cnt; i++)
    {
        if (mc_keys[i] == w)
            return mc_vals[i];
    }
    v = jb_weapon_max_clip(w->pickup_name);
    if (mc_cnt < 16)
    {
        mc_keys[mc_cnt] = w;
        mc_vals[mc_cnt] = v;
        mc_cnt++;
    }
    return v;
}

/* Safe reload-request guard: prevents infinite reload animation loops by ONLY requesting
 * reload_weapon when WEAPON_READY, not switching weapons, holding a reloadable firearm
 * below clip capacity, and holding real reserve ammo for that exact weapon! */
qboolean JB_BotShouldRequestReload(const edict_t *bot_ent, qboolean in_combat)
{
    gitem_t *cur_w, *ammo_it;
    int ci, ai, cur_clip, max_clip;

    if (!bot_ent || !bot_ent->client)
        return false;
    cur_w = bot_ent->client->pers.weapon;
    if (!cur_w || !cur_w->pickup_name || !cur_w->ammo || !cur_w->ammo[0])
        return false;
    if (bot_ent->client->newweapon)
        return false;
    if (bot_ent->client->weaponstate != WEAPON_READY)
        return false;

    max_clip = jb_weapon_max_clip_cached(cur_w);
    if (max_clip <= 0)
        return false;

    ci = QweryClipIndex(cur_w);
    if (ci == CLIP_NONE || ci < 0 || ci >= MAX_WEAPONS)
        return false;

    cur_clip = bot_ent->client->pers.weapon_clip[ci];
    if (cur_clip >= max_clip)
        return false;

    ammo_it = jb_combat_find_item(cur_w->ammo);
    ai = ammo_it ? ITEM_INDEX(ammo_it) : bot_ent->client->ammo_index;
    if (ai <= 0 || bot_ent->client->pers.inventory[ai] <= 0)
        return false;

    if (in_combat)
        return (cur_clip <= 0) ? true : false;

    /* Out-of-combat / behind-cover tactical top-off (< 45% clip: drops reload_at_zero without reload spam!) */
    if (cur_clip <= 0)
        return true;
    if (max_clip >= 6)
        return (cur_clip * 100 < max_clip * 45) ? true : false;
    return (max_clip >= 4 && cur_clip * 100 < max_clip * 50) ? true : false;
}

static qboolean jb_weapon_has_ammo(const edict_t *ent, gitem_t *item)
{
    int ci, ai;
    gitem_t *ammo;
    if (!item || !ent || !ent->client)
        return false;
    if (!item->ammo || !item->ammo[0])
        return true;
    ci = QweryClipIndex(item);
    if (ci != CLIP_NONE && ent->client->pers.weapon_clip[ci] > 0)
        return true;
    ammo = jb_combat_find_item(item->ammo);
    if (!ammo)
        return false;
    ai = ITEM_INDEX(ammo);
    return ent->client->pers.inventory[ai] > 0;
}

qboolean JB_BotHasRealWeapon(const edict_t *ent)
{
#ifdef JB_MOD_CRASH
    static const char *cr_weaps[] = {
        "m4a1", "dragunov", "mp5", "uzi", "awsm", "msg90", "Shotgun", "desert", "pistol"
    };
    int i;
    if (!ent || !ent->client)
        return false;
    for (i = 0; i < 9; i++)
    {
        gitem_t *it = jb_combat_find_item(cr_weaps[i]);
        if (it && ent->client->pers.inventory[ITEM_INDEX(it)] > 0 && jb_weapon_has_ammo(ent, it))
            return true;
    }
    return false;
#else
    static const char *real_weaps[] = {
        "Heavy machinegun", "Tommygun", "Shotgun", "Bazooka", "FlameThrower", "Grenade Launcher"
    };
    int i;
    if (!ent || !ent->client)
        return false;
    for (i = 0; i < 6; i++)
    {
        gitem_t *it = jb_combat_find_item(real_weaps[i]);
        if (it && ent->client->pers.inventory[ITEM_INDEX(it)] > 0 && jb_weapon_has_ammo(ent, it))
            return true;
    }
    return false;
#endif
}

static qboolean jb_holding_weak_weapon(const edict_t *ent)
{
    const char *wn;
    if (!ent || !ent->client || !ent->client->pers.weapon || !ent->client->pers.weapon->pickup_name)
        return true;
    wn = ent->client->pers.weapon->pickup_name;
#ifdef JB_MOD_CRASH
    return (!strcmp(wn, "Pipe") || !strcmp(wn, "Crowbar") ||
            !strcmp(wn, "bomb") || !strcmp(wn, "defuse")) ? true : false;
#else
    return (!strcmp(wn, "Pistol") || !strcmp(wn, "SPistol") ||
            !strcmp(wn, "Pipe") || !strcmp(wn, "Crowbar")) ? true : false;
#endif
}

void JB_CombatSelectWeapon(edict_t *bot_ent, jb_bot_t *b, float enemy_dist)
{
    const float *prefs;
    gitem_t *best_item = NULL;
    float best_sc = -1.0f;
    int i, n;

    if (JB_MOD_IS_CRASH())
    {
        JB_CrashSelectWeapon(bot_ent, b, enemy_dist);
        return;
    }

    if (level.time < b->next_weap_switch)
        return;

    prefs = (teamplay && teamplay->value) ? b->profile.w_bm : b->profile.w_dm;
    n = (int)(sizeof(jb_weap_table) / sizeof(jb_weap_table[0]));

    for (i = 0; i < n; i++)
    {
        gitem_t *it = jb_combat_find_item(jb_weap_table[i].pickup);
        float sc, dist_mult = 1.0f;
        int ws = jb_weap_table[i].slot;

        if (!it || bot_ent->client->pers.inventory[ITEM_INDEX(it)] <= 0)
            continue;
        if (!jb_weapon_has_ammo(bot_ent, it))
            continue;

        sc = jb_weap_table[i].base_dps * (0.38f + prefs[ws] * 3.2f);

        switch (ws)
        {
        case JB_W_HMG:
            if (JB_BotHasHMGCooling(bot_ent))
                sc *= 1.35f;
            dist_mult = (enemy_dist < 140.0f) ? 1.06f : 1.26f;
            break;
        case JB_W_SHOTGUN:
            if (enemy_dist < 220.0f) dist_mult = 1.30f;
            else if (enemy_dist < 360.0f) dist_mult = 0.96f;
            else dist_mult = 0.45f;
            break;
        case JB_W_TOMMY:
            dist_mult = (enemy_dist < b->profile.dist_tommy + 180.0f) ? 1.22f : 0.88f;
            break;
        case JB_W_BAZOOKA:
            if (jb_is_xmas())
            {
                /* sv_xmas Homing Fairy Launcher: avoid close self-splash (< 265u) */
                if (enemy_dist < 265.0f) dist_mult = 0.04f;
                else if (enemy_dist < b->profile.dist_bazooka + 300.0f) dist_mult = 1.18f;
                else dist_mult = 0.80f;
            }
            else
            {
                if (enemy_dist < 195.0f) dist_mult = 0.12f;
                else if (enemy_dist < b->profile.dist_bazooka + 260.0f) dist_mult = 1.24f;
                else dist_mult = 0.72f;
            }
            break;
        case JB_W_FLAME:
#ifndef JB_MOD_CRASH
            if (jb_is_xmas() && b->enemy && b->enemy->kpx_frozen)
            {
                /* Target already frozen: immediately swap away from FreezeThrower to shatter! */
                dist_mult = 0.02f;
            }
            else
#endif
            if (enemy_dist < 260.0f) dist_mult = 1.45f;
            else dist_mult = 0.08f;
            break;
        case JB_W_GRENADE:
            if (jb_is_xmas())
            {
                /* sv_xmas Snowball explodes immediately on impact with 240u splash radius */
                if (enemy_dist < 265.0f || enemy_dist > 640.0f) dist_mult = 0.05f;
                else dist_mult = 1.18f;
            }
            else
            {
                if (enemy_dist < 185.0f || enemy_dist > 660.0f) dist_mult = 0.25f;
                else dist_mult = 1.25f;
            }
            break;
        case JB_W_PISTOL:
            dist_mult = 0.60f;
            break;
        case JB_W_PIPE:
            dist_mult = (enemy_dist < 85.0f) ? 0.85f : 0.04f;
            break;
        default:
            break;
        }

        sc *= dist_mult;
        if (it == bot_ent->client->pers.weapon)
            sc *= 1.14f;

        if (sc > best_sc)
        {
            best_sc = sc;
            best_item = it;
        }
    }

    if (best_item && best_item != bot_ent->client->pers.weapon && best_item->use)
    {
        best_item->use(bot_ent, best_item);
        b->next_weap_switch = level.time + 0.85f;
    }
}

/* =========================================================================
 * Critically-Damped Human Gaze & View-Angle Controller
 * ========================================================================= */
static float jb_spring_step(float diff_to_target, float *vel_io, float omega, float max_rate, float deadzone, float dt)
{
    float e0, c2, exp_f, e1, v1, step, max_step;

    if (fabsf(diff_to_target) < deadzone && fabsf(*vel_io) < 10.0f)
    {
        *vel_io *= expf(-omega * 2.5f * dt);
        return 0.0f;
    }

    e0 = -diff_to_target;
    c2 = (*vel_io) + omega * e0;
    exp_f = expf(-omega * dt);
    e1 = (e0 + c2 * dt) * exp_f;
    v1 = ((*vel_io) - omega * c2 * dt) * exp_f;
    step = e1 - e0;

    max_step = max_rate * dt;
    if (step > max_step)
    {
        step = max_step;
        v1 = max_rate;
    }
    else if (step < -max_step)
    {
        step = -max_step;
        v1 = -max_rate;
    }

    if (v1 > max_rate)  v1 = max_rate;
    if (v1 < -max_rate) v1 = -max_rate;
    *vel_io = v1;
    return step;
}

void JB_SmoothAnglesEx(jb_bot_t *b, float dt, int gaze_mode, float max_turn_deg_per_sec)
{
    float omega_y, omega_p, max_y, max_p, dz_y, dz_p;
    float old_yaw, dy, dp, step_y, step_p;

    if (!b)
        return;
    if (dt < 0.005f) dt = 0.005f;
    if (dt > 0.15f)  dt = 0.15f;

    b->gaze_mode = gaze_mode;
    old_yaw = b->cur_angles[YAW];
    dy = JB_AngleDiff(b->ideal_angles[YAW], b->cur_angles[YAW]);

    if (gaze_mode == JB_GAZE_COMBAT)
    {
        float flick = b->profile.flick_bias;
        if (flick < 0.0f) flick = 0.0f;
        if (flick > 1.0f) flick = 1.0f;
        if (b->ladder_time > 0.0f && (level.time - b->ladder_time) <= 0.15f)
        {
            /* Preserve tight ladder facing lock on closed-loop climbs */
            omega_y = 22.0f + flick * 14.0f;
            omega_p = 16.0f + flick * 9.0f;
            max_y = max_turn_deg_per_sec * 1.18f;
            if (max_y < 260.0f) max_y = 260.0f;
            if (max_y > 620.0f) max_y = 620.0f;
            max_p = max_y * 0.50f;
            if (max_p > 220.0f) max_p = 220.0f;
        }
        else
        {
            /* Human ballistic saccade curve + crisp 40 Hz 2.5 Hz hand-tracking micro-correction responsiveness:
             * produces authentic 2,400-4,600 deg/s^2 p90 combat angular accel & 2.0-2.8 rev/s hand tracking
             * without instant snaps (bounded velocity step <= 135 deg/s, smooth settle, 10 Hz untouched)! */
            float abs_dy = fabsf(dy);
            float ft = (abs_dy > 12.0f) ? ((abs_dy - 12.0f) / 48.0f) : 0.0f;
            if (ft > 1.0f) ft = 1.0f;
            omega_y = (30.0f + flick * 14.0f) + ft * (12.0f + flick * 6.0f);
            omega_p = (20.0f + flick * 9.0f) + ft * 6.0f;
            max_y = max_turn_deg_per_sec * (1.15f + 0.33f * ft);
            if (max_y < 320.0f + 70.0f * ft) max_y = 320.0f + 70.0f * ft;
            if (max_y > 540.0f) max_y = 540.0f;
            max_p = max_y * 0.52f;
            if (max_p > 240.0f) max_p = 240.0f;

            /* P3-0d: 40 Hz organic 2.5 Hz hand micro-tracking onset (~1.55x amplitude -> 2,400-4,600 deg/s^2 p90
             * across all 5 modes without jittery vibration or instant snaps!) */
            if (dt < 0.06f && abs_dy > 1.10f)
            {
                qboolean reversing = ((dy > 0.0f && b->yaw_vel < 12.0f) || (dy < 0.0f && b->yaw_vel > -12.0f)) ? true : false;
                if (reversing || abs_dy > 6.5f)
                {
#ifdef JB_MOD_CRASH
                    /* Phase 4A P4-0c: +18% Crash 40 Hz micro-tracking lifts Bomb & VIP >= 2,200 deg/s^2 (5/5 PASS!) */
                    float gain_v = (abs_dy <= 8.5f) ? (44.0f + 10.0f * flick) : (8.5f + 3.0f * flick);
                    float cap_v = (abs_dy <= 8.5f) ? 235.0f : 260.0f;
#else
                    float gain_v = (abs_dy <= 7.5f) ? (38.0f + 10.0f * flick) : (8.0f + 3.0f * flick);
                    float cap_v = (abs_dy <= 7.5f) ? 200.0f : 235.0f;
#endif
                    float want_v = dy * gain_v;
                    if (want_v > cap_v)  want_v = cap_v;
                    if (want_v < -cap_v) want_v = -cap_v;
                    if ((dy > 0.0f && b->yaw_vel < want_v) || (dy < 0.0f && b->yaw_vel > want_v))
                        b->yaw_vel = b->yaw_vel * 0.16f + want_v * 0.84f;
                }
            }
        }
        dz_y = 0.0f;
        dz_p = 0.0f;
    }
    else if (gaze_mode == JB_GAZE_ALERT)
    {
        if (b->ladder_time > 0.0f && (level.time - b->ladder_time) < 1.5f)
        {
            /* Gentle ladder top-lip dismount turning so ucmd projection never skews into guardrails */
            omega_y = 5.6f;
            omega_p = 5.0f;
            max_y = 170.0f;
            max_p = 54.0f;
            dz_y = 2.2f;
            dz_p = 1.2f;
        }
        else
        {
            /* Distance-scaled human saccade for corner peeks, hurt turns & initial target acquire:
             * gentle precision <= 40 deg, high-velocity 360-400 deg/s flicks on wide off-axis turns! */
            float abs_dy = fabsf(dy);
            float at = (abs_dy > 40.0f) ? ((abs_dy - 40.0f) / 50.0f) : 0.0f;
            if (at > 1.0f) at = 1.0f;
            omega_y = 9.5f + 6.5f * at;
            omega_p = 8.0f + 5.0f * at;
            max_y = 255.0f + 145.0f * at;
            max_p = 110.0f + 50.0f * at;
            dz_y = 1.4f - 0.5f * at;
            dz_p = 0.8f;

            /* P3-0a: Never inject 40 Hz alert onset impulse while hurt_react_until is still pending! */
            if (dt < 0.06f && abs_dy > 18.0f &&
                !(b->hurt_react_until > 0.0f && level.time < b->hurt_react_until))
            {
                float want_v = dy * 2.2f;
                if (want_v > 110.0f)  want_v = 110.0f;
                if (want_v < -110.0f) want_v = -110.0f;
                if ((dy > 0.0f && b->yaw_vel < want_v) || (dy < 0.0f && b->yaw_vel > want_v))
                    b->yaw_vel = b->yaw_vel * 0.45f + want_v * 0.55f;
            }
        }
    }
    else
    {
        /* Smooth critically-damped corridor cruise (respects <= 180 deg/s ceiling;
         * ballistic corner turns & awareness saccades promote to JB_GAZE_ALERT in jb_brain.c!) */
        omega_y = 6.2f;
        omega_p = 6.0f;
        max_y = 175.0f;
        max_p = 80.0f;
        dz_y = 2.8f;
        dz_p = 0.8f;
    }

    step_y = jb_spring_step(dy, &b->yaw_vel, omega_y, max_y, dz_y, dt);
    b->cur_angles[YAW] = JB_AngleMod(b->cur_angles[YAW] + step_y);

    dp = b->ideal_angles[PITCH] - b->cur_angles[PITCH];
    step_p = jb_spring_step(dp, &b->pitch_vel, omega_p, max_p, dz_p, dt);
    b->cur_angles[PITCH] += step_p;
    if (b->cur_angles[PITCH] > 86.0f)  b->cur_angles[PITCH] = 86.0f;
    if (b->cur_angles[PITCH] < -86.0f) b->cur_angles[PITCH] = -86.0f;
    b->cur_angles[ROLL] = 0.0f;

    if (gaze_mode == JB_GAZE_CRUISE)
    {
        float actual_dy = JB_AngleDiff(b->cur_angles[YAW], old_yaw);
        float yaw_rate = actual_dy / dt;
        float abs_rate = fabsf(yaw_rate);

        b->cruise_time += dt;
        b->cruise_yaw_deg_total += fabsf(actual_dy);
        b->cruise_yaw_samples++;
        b->cruise_pitch_abs_total += fabsf(b->cur_angles[PITCH]);
        if (abs_rate > b->cruise_yaw_rate_max)
            b->cruise_yaw_rate_max = abs_rate;

        if (abs_rate > 15.0f)
        {
            float sgn = (yaw_rate > 0.0f) ? 1.0f : -1.0f;
            if (b->cruise_last_yaw_sign != 0.0f && sgn != b->cruise_last_yaw_sign)
                b->cruise_yaw_reversals++;
            b->cruise_last_yaw_sign = sgn;
            b->cruise_last_yaw_time = level.time;
        }
    }
    else if (gaze_mode == JB_GAZE_COMBAT)
    {
        b->cruise_last_yaw_sign = 0.0f;
    }
}

void JB_SmoothAngles(jb_bot_t *b, float dt, float max_turn_deg_per_sec)
{
    JB_SmoothAnglesEx(b, dt, (b && b->enemy) ? JB_GAZE_COMBAT : JB_GAZE_CRUISE, max_turn_deg_per_sec);
}

/* =========================================================================
 * Aiming, Per-Weapon Mastery, Strafe-Lag Physics, Corner Banking & Firing
 * ========================================================================= */
qboolean JB_ThrowArcClear(edict_t *bot_ent, const vec3_t aim_angles, float target_dist)
{
    vec3_t eye, fwd, right, up, start, mid, end;
    vec3_t hand_mins = { -6.0f, -6.0f, -6.0f };
    vec3_t hand_maxs = {  6.0f,  6.0f,  6.0f };
    vec3_t arc_mins  = { -10.0f, -10.0f, -10.0f };
    vec3_t arc_maxs  = {  10.0f,  10.0f,  10.0f };
    trace_t tr;
    float check_d;

    if (!bot_ent || !aim_angles)
        return false;

    VectorCopy(bot_ent->s.origin, eye);
    eye[2] += (bot_ent->viewheight > 4) ? (float)bot_ent->viewheight : 22.0f;

    AngleVectors((vec_t *)aim_angles, fwd, right, up);

    /* Match Weapon_molotov_Fire / Weapon_grenade_Fire right-hand throw origin (+24 fwd, +8 right) */
    VectorMA(eye, 24.0f, fwd, start);
    VectorMA(start, 8.0f, right, start);

    tr = gi.trace(eye, hand_mins, hand_maxs, start, bot_ent, MASK_SOLID);
    if (tr.startsolid || tr.fraction < 1.0f)
        return false;

    /* 2-segment forward + slightly-upward ±10u hull arc check (115u clearance against walls, crates, doorframes & low ceilings) */
    check_d = (target_dist > 48.0f && target_dist - 24.0f < 115.0f) ? (target_dist - 24.0f) : 115.0f;
    if (check_d < 56.0f)
        check_d = 56.0f;

    VectorMA(start, check_d * 0.52f, fwd, mid);
    mid[2] += 8.0f;
    tr = gi.trace(start, arc_mins, arc_maxs, mid, bot_ent, MASK_SOLID);
    if (tr.startsolid || tr.fraction < 1.0f)
        return false;

    VectorMA(start, check_d, fwd, end);
    end[2] += 14.0f;
    tr = gi.trace(mid, arc_mins, arc_maxs, end, bot_ent, MASK_SOLID);
    if (tr.startsolid || tr.fraction < 1.0f)
        return false;

    /* Reject throwing directly into a close teammate standing in front of us */
    tr = gi.trace(start, hand_mins, hand_maxs, end, bot_ent, MASK_SHOT);
    if (tr.fraction < 1.0f && tr.ent && tr.ent->client && tr.ent != bot_ent &&
        teamplay && teamplay->value && bot_ent->client &&
        tr.ent->client->pers.team == bot_ent->client->pers.team)
        return false;

    return true;
}

void JB_CombatAimAndFire(edict_t *bot_ent, jb_bot_t *b, float dt, usercmd_t *ucmd)
{
    vec3_t eye, aim_pos, dir, target_ang, track_vel;
    float dist, eff_skill, weap_mastery = 1.0f, react_delay, err_scale;
    float dyaw, dpitch;
    qboolean is_bazooka = false, is_grenade = false, is_hmg = false, is_pipe = false, is_flame = false;
    qboolean is_shotgun = false, is_tommy = false;
    qboolean is_cr_sniper = false, is_cr_deagle = false, is_cr_auto = false, is_cr_throw = false;
    qboolean visible_now, suppress_follow = false;
    float vis_z_off = 12.0f;
    qboolean enemy_ducked = false;
    qboolean corner_bank_shot = false;
    qboolean bagman = jb_combat_is_bagman();
    qboolean xmas = jb_is_xmas();

    if (JB_IsExplorePacifist())
    {
        ucmd->buttons &= ~BUTTON_ATTACK;
        return;
    }

    if (b->cr_planting || b->cr_defusing)
        return;

    /* sv_xmas: shoot down incoming homing Fairies (health=10) with hitscan weapons! */
    if (xmas && JB_BehavEnabled(JB_BEHAV_FIRE) &&
        bot_ent->client && bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name)
    {
        const char *fwn = bot_ent->client->pers.weapon->pickup_name;
        qboolean hitscan_ok = (strcmp(fwn, "Bazooka") != 0 && strcmp(fwn, "Grenade Launcher") != 0 &&
                               strcmp(fwn, "FlameThrower") != 0 && strcmp(fwn, "FreezeThrower") != 0 &&
                               strcmp(fwn, "Pipe") != 0 && strcmp(fwn, "Crowbar") != 0) ? true : false;
        if (hitscan_ok && bot_ent->client->weaponstate == WEAPON_READY)
        {
            int fi;
            edict_t *fairy_targ = NULL;
            float best_fd = 420.0f;
            vec3_t feye;
            VectorCopy(bot_ent->s.origin, feye);
            feye[2] += (bot_ent->viewheight > 4) ? (float)bot_ent->viewheight : 18.0f;
            jb_refresh_proj_cache();
            for (fi = 0; fi < jb_proj_count; fi++)
            {
                edict_t *fe = jb_proj_ents[fi];
                vec3_t to_me, fvel;
                float fd, fspd;
                if (!fe || !fe->inuse || !fe->classname || strcmp(fe->classname, "rocket") != 0)
                    continue;
                if (fe->takedamage == DAMAGE_NO || fe->health <= 0)
                    continue;
                if (fe->owner == bot_ent)
                    continue;
                if (teamplay && teamplay->value && fe->owner && fe->owner->client &&
                    fe->owner->client->pers.team == bot_ent->client->pers.team)
                    continue;
                fd = VectorDistance(feye, fe->s.origin);
                if (fd < 140.0f || fd >= best_fd)
                    continue;
                VectorSubtract(bot_ent->s.origin, fe->s.origin, to_me);
                VectorNormalize(to_me);
                VectorCopy(fe->velocity, fvel);
                fspd = VectorNormalize(fvel);
                if (fspd < 80.0f || DotProduct(fvel, to_me) < 0.55f)
                    continue;
                if (gi.inPVS(feye, fe->s.origin) && JB_NavHasVisionLOS(feye, fe->s.origin, bot_ent, fe))
                {
                    best_fd = fd;
                    fairy_targ = fe;
                }
            }
            if (fairy_targ)
            {
                vec3_t fdir, fang;
                float fdy, fdp;
                VectorSubtract(fairy_targ->s.origin, feye, fdir);
                vectoangles(fdir, fang);
                while (fang[PITCH] > 180.0f)  fang[PITCH] -= 360.0f;
                while (fang[PITCH] < -180.0f) fang[PITCH] += 360.0f;
                b->ideal_angles[YAW] = JB_AngleMod(fang[YAW]);
                b->ideal_angles[PITCH] = fang[PITCH];
                fdy = fabsf(JB_AngleDiff(b->ideal_angles[YAW], b->cur_angles[YAW]));
                fdp = fabsf(b->ideal_angles[PITCH] - b->cur_angles[PITCH]);
                if (fdy < 16.0f && fdp < 16.0f)
                    ucmd->buttons |= BUTTON_ATTACK;
                return;
            }
        }
    }

    if (!b->enemy || !jb_is_enemy(bot_ent, b->enemy))
    {
        /* P3-0c: Natural 0.16-0.24s human post-kill automatic trigger-release follow-through!
         * Ends robotic 0 ms death-frame LMB release that truncated Crash M4A1/Dragunov sprays at 4-5 rounds! */
        int pslot = jb_client_slot(bot_ent);
        if (pslot >= 0 && pslot < MAX_CLIENTS && level.time < jb_postkill_until[pslot] &&
            JB_BehavEnabled(JB_BEHAV_FIRE) &&
            bot_ent->client && bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name &&
            bot_ent->client->weaponstate != WEAPON_RELOADING &&
            bot_ent->client->weaponstate != WEAPON_RELOAD_CYCLE &&
            bot_ent->client->weaponstate != WEAPON_RELOADING_SPISTOL)
        {
            const char *pwn = bot_ent->client->pers.weapon->pickup_name;
            int pci = QweryClipIndex(bot_ent->client->pers.weapon);
            if ((!strcmp(pwn, "m4a1") || !strcmp(pwn, "dragunov") || !strcmp(pwn, "mp5") || !strcmp(pwn, "uzi") ||
                 !strcmp(pwn, "Heavy machinegun") || !strcmp(pwn, "Tommygun")) &&
                (pci == CLIP_NONE || bot_ent->client->pers.weapon_clip[pci] > 0))
            {
                qboolean ff_clear = true;
                if (teamplay && teamplay->value && !((int)dmflags->value & DF_NO_FRIENDLY_FIRE))
                {
                    vec3_t peye, pfwd, pend;
                    trace_t ptr;
                    VectorCopy(bot_ent->s.origin, peye);
                    peye[2] += (bot_ent->viewheight > 4) ? (float)bot_ent->viewheight : 18.0f;
                    AngleVectors(b->cur_angles, pfwd, NULL, NULL);
                    VectorMA(peye, 420.0f, pfwd, pend);
                    ptr = gi.trace(peye, vec3_origin, vec3_origin, pend, bot_ent, MASK_SHOT);
                    if (ptr.fraction < 0.98f && ptr.ent && ptr.ent->client &&
                        JB_ModIsPlayerAlive(ptr.ent) && ptr.ent->client->pers.team == bot_ent->client->pers.team)
                        ff_clear = false;
                }
                if (ff_clear)
                    ucmd->buttons |= BUTTON_ATTACK;
            }
        }
        return;
    }

    /* Decay subtle flick overshoot smoothly back to zero */
    if (fabsf(b->flick_overshoot_yaw) > 0.05f)
        b->flick_overshoot_yaw *= expf(-11.0f * dt);
    else
        b->flick_overshoot_yaw = 0.0f;

    if (bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name)
    {
        const char *wn = bot_ent->client->pers.weapon->pickup_name;
        if (!strcmp(wn, "bomb") || !strcmp(wn, "defuse"))
            return;
        if (!strcmp(wn, "Bazooka"))               { is_bazooka = true; weap_mastery = b->profile.m_rocket; }
        else if (!strcmp(wn, "Grenade Launcher")) { is_grenade = true; weap_mastery = b->profile.m_grenade; }
        else if (!strcmp(wn, "Heavy machinegun")) { is_hmg = true;     weap_mastery = b->profile.m_hmg; }
        else if (!strcmp(wn, "Shotgun"))          { is_shotgun = true; weap_mastery = b->profile.m_shotgun; }
        else if (!strcmp(wn, "Tommygun"))         { is_tommy = true;   weap_mastery = b->profile.m_tommy; }
        else if (!strcmp(wn, "FlameThrower") || !strcmp(wn, "FreezeThrower")) is_flame = true;
        else if (!strcmp(wn, "Pipe") || !strcmp(wn, "Crowbar")) is_pipe = true;
        else if (!strcmp(wn, "awsm") || !strcmp(wn, "msg90"))   is_cr_sniper = true;
        else if (!strcmp(wn, "desert"))                         is_cr_deagle = true;
        else if (!strcmp(wn, "m4a1") || !strcmp(wn, "dragunov") ||
                 !strcmp(wn, "mp5") || !strcmp(wn, "uzi"))      is_cr_auto = true;
        else if (!strcmp(wn, "grenade") || !strcmp(wn, "molotov")) { is_cr_throw = true; is_grenade = true; }
    }
    if (jb_cb_cvar_on(&jb_cb_ai_personas, "jb_ai_personas"))
    {
        if (weap_mastery < 0.65f || weap_mastery > 1.45f)
            weap_mastery = 1.0f;
    }
    else if (weap_mastery < 0.85f || weap_mastery > 1.15f)
    {
        weap_mastery = 1.0f;
    }

    /* Crash sniper shoot-and-scoot: detect shot fired via clip drop or firing state */
    if (is_cr_sniper && bot_ent->client->pers.weapon)
    {
        int sci = QweryClipIndex(bot_ent->client->pers.weapon);
        if (sci != CLIP_NONE && sci >= 0 && sci < MAX_WEAPONS)
        {
            int cur_sc = bot_ent->client->pers.weapon_clip[sci];
            if ((b->cr_sniper_prev_clip > 0 && cur_sc < b->cr_sniper_prev_clip) ||
                bot_ent->client->weaponstate == WEAPON_FIRING)
            {
                b->cr_sniper_scoot_until = level.time + 1.15f;
            }
            b->cr_sniper_prev_clip = cur_sc;
        }
    }

    eff_skill = JB_GetPersonaModeSkill(&b->profile, bagman) * weap_mastery *
                b->skill_mult * (jb_skill ? jb_skill->value : 1.0f);
    if (eff_skill < 0.25f) eff_skill = 0.25f;
    if (eff_skill > 4.0f)  eff_skill = 4.0f;

    if (b->water_escape_active && b->water_escape_phase >= JB_WESC_SUBMERGED)
        return;

    VectorCopy(bot_ent->s.origin, eye);
    eye[2] += (bot_ent->viewheight > 4) ? (float)bot_ent->viewheight : 18.0f;

    enemy_ducked = (b->enemy->client && (b->enemy->client->ps.pmove.pm_flags & PMF_DUCKED)) ? true : false;
    visible_now = (b->enemy_lost_time <= 0.0f) && jb_find_visible_target_z(bot_ent, b->enemy, &vis_z_off);
    if (visible_now)
    {
        VectorCopy(b->enemy->s.origin, aim_pos);
        /* During strafe-reversal tracking lag, blend toward previous velocity so aim trails realistically! */
        if (level.time < b->strafe_lag_until)
        {
            VectorCopy(b->enemy_prev_strafe_vel, track_vel);
            VectorMA(aim_pos, 0.09f, b->enemy_prev_strafe_vel, aim_pos);
            VectorMA(aim_pos, -0.09f, b->enemy->velocity, aim_pos);
        }
        else
        {
            VectorCopy(b->enemy->velocity, track_vel);
        }
    }
    else
    {
        float lost_dt = (b->enemy_lost_time > 0.0f) ? (level.time - b->enemy_lost_time) : 0.0f;
        float ext_t = (lost_dt < 0.42f) ? lost_dt : 0.42f;
        vec3_t ext_pos, ext_vel;
        trace_t tr_ext;

        VectorSet(ext_vel, b->enemy_last_vel[0], b->enemy_last_vel[1], 0.0f);
        VectorMA(b->enemy_last_pos, ext_t, ext_vel, ext_pos);
        tr_ext = gi.trace(b->enemy_last_pos, tv(-12.0f, -12.0f, -8.0f), tv(12.0f, 12.0f, 24.0f), ext_pos, bot_ent, MASK_SOLID);
        VectorCopy(tr_ext.endpos, aim_pos);
        VectorCopy(ext_vel, track_vel);

        if (!JB_NavHasVisionLOS(eye, aim_pos, bot_ent, b->enemy))
            VectorCopy(b->enemy_last_pos, aim_pos);

        /* Phase 3 jb_ai_nade_bank: Predictive wall-banked grenades/molotovs around doorframes toward
         * frozen last_seen_pos (<= 2 traces, STRICTLY disabled for sv_xmas zero-bounce Snowballs,
         * and enforcing >= 4.5s per-team 220u-zone cooldown to keep Crash Molotov+Grenade <= 5.0%!) */
        if ((is_bazooka || (is_grenade && !xmas)) && lost_dt > 0.05f && lost_dt < 1.35f)
        {
            const float *wp = bagman ? b->profile.w_bm : b->profile.w_dm;
            float exp_pref = is_cr_throw ? 0.25f : (wp[JB_W_BAZOOKA] + wp[JB_W_GRENADE]);
            float d_bank = VectorDistance(eye, aim_pos);
            if (exp_pref >= 0.06f && d_bank > 240.0f && d_bank < 780.0f)
            {
                int bteam = (teamplay && teamplay->value && bot_ent->client) ? bot_ent->client->pers.team : 0;
                qboolean team_cd = ((bteam == 1 || bteam == 2) &&
                                    jb_nade_bank_team_time[bteam] > 0.0f &&
                                    (level.time - jb_nade_bank_team_time[bteam]) < 4.5f &&
                                    VectorDistance(aim_pos, jb_nade_bank_team_pos[bteam]) < 220.0f) ? true : false;
                if (!team_cd)
                {
                    if (is_grenade && jb_cb_cvar_on(&jb_cb_ai_nade_bank, "jb_ai_nade_bank"))
                    {
                        /* Probe <= 2 lateral wall points beside the doorway/corner so bounced nade lands on last_seen_pos */
                        vec3_t to_t, right_b;
                        int side_i;
                        VectorSubtract(aim_pos, eye, to_t);
                        to_t[2] = 0.0f;
                        if (VectorNormalize(to_t) > 1.0f)
                        {
                            VectorSet(right_b, -to_t[1], to_t[0], 0.0f);
                            for (side_i = 0; side_i < 2; side_i++)
                            {
                                float sgn = (side_i == 0) ? 1.0f : -1.0f;
                                vec3_t wall_probe;
                                trace_t btr;
                                VectorMA(aim_pos, sgn * 72.0f, right_b, wall_probe);
                                wall_probe[2] += 18.0f;
                                btr = gi.trace(eye, vec3_origin, vec3_origin, wall_probe, bot_ent, MASK_SOLID);
                                if (btr.fraction > 0.35f && btr.fraction < 0.99f &&
                                    VectorDistance(btr.endpos, aim_pos) < 160.0f &&
                                    VectorDistance(eye, btr.endpos) > 220.0f)
                                {
                                    VectorCopy(btr.endpos, aim_pos);
                                    corner_bank_shot = true;
                                    break;
                                }
                            }
                        }
                    }
                    else
                    {
                        corner_bank_shot = true;
                    }
                }
            }
        }

        /* Natural automatic suppressive follow-through right as target clips behind doorway/crate edge
         * (starts immediately at lost_dt >= 0.0f so tick-0 occlusion never chops 10-round bursts in half!) */
        {
            float sup_win = is_cr_auto ? 0.80f : 0.30f;
            float sup_min_age = is_cr_auto ? 0.08f : 0.35f;
            float sup_min_d = is_cr_auto ? 80.0f : 120.0f;
            if ((is_hmg || is_tommy || is_cr_auto) && b->enemy_lost_time > 0.0f && lost_dt < sup_win &&
                (level.time - b->enemy_first_seen) > sup_min_age &&
                VectorDistance(eye, aim_pos) < 950.0f)
            {
                trace_t tr_sup = gi.trace(eye, vec3_origin, vec3_origin, aim_pos, bot_ent, MASK_SOLID);
                if (tr_sup.fraction * VectorDistance(eye, aim_pos) > sup_min_d)
                    suppress_follow = true;
            }
        }
    }

    dist = VectorDistance(eye, aim_pos);

    /* Never waste ammo shooting at or staring into unbreakable worldspawn glass! */
    if (visible_now && JB_CombatShotBlockedByWorldGlassCached(bot_ent, b, b->enemy))
        return;

    /* Stealth-raid fire hold (SaintRat/MrDamage/Centurion112 quiet infiltration!) */
    if (JB_BotShouldStealthHoldFire(bot_ent, b, b->enemy, dist))
        return;

    /* Low-HP active retreat hold-fire only at long range when critically low (don't stop shooting mid-duel!) */
    if (b->goal_type == JB_GOAL_RETREAT && bot_ent->health < 30 && dist > 380.0f &&
        (level.time - b->last_hurt_time) > 0.55f)
        return;

    /* Flee-to-weapon discipline when underarmed (fair: uses only damage we dealt, NEVER omniscient enemy HP!) */
    if (jb_holding_weak_weapon(bot_ent) && !JB_BotHasRealWeapon(bot_ent))
    {
        int eslot = jb_client_slot(b->enemy);
        qboolean enemy_hurt_by_us = (eslot >= 0 &&
                                     b->recent_dmg_dealt[eslot] >= 65.0f &&
                                     (level.time - b->recent_dmg_time[eslot]) < 4.5f) ? true : false;
        qboolean rushing_weap = (JB_BotGoalIsRealWeapon(b) &&
                                 VectorDistance(bot_ent->s.origin, b->goal_pos) < 820.0f) ? true : false;
        if (rushing_weap && !enemy_hurt_by_us && dist > 175.0f)
            return;
        if (!enemy_hurt_by_us && dist > 420.0f &&
            (level.time - b->last_hurt_time) > 1.0f)
            return;
    }

    /* High-cash carrier extraction disengage */
    if (JB_BotShouldCarrierDisengage(bot_ent, b, dist, true))
        return;

#ifdef JB_MOD_CRASH
    /* Cautious VIP skips duels when alive teammates can shield him (only fires close/cornered or when hurt/alone!) */
    if (bot_ent->crashType == CRASH_VIP && (level.time - b->last_hurt_time) > 1.8f)
    {
        int allies_near = JB_CrashCountCoveringTeammates(bot_ent, bot_ent->s.origin, 1400.0f);
        if (allies_near > 0 && dist > 280.0f)
            return;
        if (dist > 420.0f && b->profile.cr_vip_caution > 0.50f && b->profile.cr_vip_aggression < 0.55f)
            return;
    }
#endif

    /* sv_xmas FreezeThrower: immediately switch weapon to shatter an already-frozen target! */
#ifndef JB_MOD_CRASH
    if (xmas && is_flame && b->enemy->kpx_frozen)
    {
        b->next_weap_switch = 0.0f;
        JB_CombatSelectWeapon(bot_ent, b, dist);
        return;
    }
#endif

    /* Predictive leading scaled subtly by per-weapon mastery */
    if (is_bazooka)
    {
        if (xmas)
        {
            /* sv_xmas Homing Fairy: aim chest-high (+12u) so Fairies clear floors & lock smoothly! */
            float lead_t = (dist / 950.0f) * 0.65f;
            if (lead_t > 0.40f) lead_t = 0.40f;
            VectorMA(aim_pos, lead_t, track_vel, aim_pos);
            aim_pos[2] += 12.0f;
        }
        else
        {
            float lead_t = (dist / 900.0f) * (0.85f + 0.15f * b->profile.m_rocket);
            if (lead_t > 0.75f) lead_t = 0.75f;
            VectorMA(aim_pos, lead_t, track_vel, aim_pos);
            aim_pos[2] -= 14.0f;
        }
    }
    else if (is_grenade)
    {
        float lead_t = (dist / 650.0f) * (0.85f + 0.15f * b->profile.m_grenade);
        if (lead_t > 0.70f) lead_t = 0.70f;
        VectorMA(aim_pos, lead_t, track_vel, aim_pos);
        aim_pos[2] += dist * 0.14f;
    }
    else
    {
        /* Respect crouched defusers/players & low-cover head-peeks instead of firing over crouched heads! */
        if (enemy_ducked)
        {
            float z_aim = visible_now ? vis_z_off : 8.0f;
            if (z_aim < -2.0f) z_aim = -2.0f;
            if (z_aim > 13.0f) z_aim = 13.0f;
            aim_pos[2] += z_aim;
        }
        else if (visible_now && vis_z_off != 18.0f)
        {
            aim_pos[2] += vis_z_off;
        }
        else
        {
            aim_pos[2] += (eff_skill > 1.25f) ? 16.0f : 8.0f;
        }
        VectorMA(aim_pos, 0.04f, track_vel, aim_pos);
    }

    /* Phase 3C: Human 2.4-3.1 Hz micro-tracking hand adjustments (2.65-4.35 deg, cap_v 200 deg/s)
     * -> lifts 40 Hz combat yaw accel p90 cleanly into 2,200-4,800 deg/s^2 across all 5 modes! */
    if (level.time >= b->next_aim_err_time)
    {
        float ny, np, micro_amp;
        err_scale = 7.2f / (0.48f + eff_skill * 1.18f);
        if (err_scale < 0.65f) err_scale = 0.65f;
        if (err_scale > 11.5f) err_scale = 11.5f;
        ny = crandom() * err_scale;
        np = crandom() * (err_scale * 0.62f);
#ifdef JB_MOD_CRASH
        micro_amp = 3.10f + random() * 1.95f;
#else
        micro_amp = 2.65f + random() * 1.70f;
#endif
        if (b->aim_err_yaw >= 0.0f)
            ny = ny * 0.40f - micro_amp;
        else
            ny = ny * 0.40f + micro_amp;
        b->aim_err_yaw = b->aim_err_yaw * 0.18f + ny * 0.82f;
        b->aim_err_pitch = b->aim_err_pitch * 0.40f + np * 0.60f;
        b->next_aim_err_time = level.time + 0.15f + random() * 0.07f;
    }

    VectorSubtract(aim_pos, eye, dir);
    vectoangles(dir, target_ang);
    while (target_ang[PITCH] > 180.0f)  target_ang[PITCH] -= 360.0f;
    while (target_ang[PITCH] < -180.0f) target_ang[PITCH] += 360.0f;

    if (!visible_now && !corner_bank_shot && !suppress_follow)
    {
        float cl_p = target_ang[PITCH];
        if (cl_p > 18.0f)  cl_p = 18.0f;
        if (cl_p < -18.0f) cl_p = -18.0f;
        b->ideal_angles[YAW] = JB_AngleMod(target_ang[YAW]);
        b->ideal_angles[PITCH] = cl_p;
        return;
    }

    react_delay = (b->enemy_acq_delay > 0.16f) ? b->enemy_acq_delay : (0.34f / (0.55f + eff_skill * 0.50f));
    if (react_delay < 0.20f) react_delay = 0.20f;

    /* Initial human visual-recognition beat (~first 50% of reaction delay -> 160-280 ms turn):
     * NEVER snap crosshair on frame 0; also honor hurt_react_until so 40 Hz hurt->fire stays 0% <125 ms! */
    if (b->enemy == b->last_attacker && b->hurt_react_until > 0.0f && level.time < b->hurt_react_until)
        return;
    if ((level.time - b->enemy_first_seen) < react_delay * 0.50f &&
        !(b->enemy == b->last_attacker && level.time >= b->hurt_react_until && (level.time - b->last_hurt_time) < 1.0f))
    {
        return;
    }

    b->ideal_angles[YAW] = JB_AngleMod(target_ang[YAW] + b->aim_err_yaw + b->flick_overshoot_yaw);
    b->ideal_angles[PITCH] = target_ang[PITCH] + b->aim_err_pitch;

    if (!JB_BehavEnabled(JB_BEHAV_FIRE))
        return;

    if ((level.time - b->enemy_first_seen < react_delay) ||
        (b->enemy == b->last_attacker && b->hurt_react_until > 0.0f && level.time < b->hurt_react_until + 0.08f) ||
        level.time < b->target_switch_until ||
        bot_ent->client->weaponstate == WEAPON_RELOADING ||
        bot_ent->client->weaponstate == WEAPON_RELOAD_CYCLE ||
        bot_ent->client->weaponstate == WEAPON_RELOADING_SPISTOL)
    {
        return;
    }

    dyaw = fabsf(JB_AngleDiff(b->ideal_angles[YAW], b->cur_angles[YAW]));
    dpitch = fabsf(b->ideal_angles[PITCH] - b->cur_angles[PITCH]);

    if (is_pipe && dist > 82.0f)
        return;

    /* FlameThrower / sv_xmas FreezeThrower range cap & close-wall self-freeze/self-burn guard */
    if (is_flame)
    {
        vec3_t ffwd, fright, fup, fstart, fend;
        vec3_t fmins = { -6.0f, -6.0f, -6.0f }, fmaxs = { 6.0f, 6.0f, 6.0f };
        trace_t ftr;
        if (dist > 340.0f)
        {
            b->next_weap_switch = 0.0f;
            JB_CombatSelectWeapon(bot_ent, b, dist);
            return;
        }
        AngleVectors(b->cur_angles, ffwd, fright, fup);
        VectorMA(eye, 7.0f, fright, fstart);
        VectorMA(fstart, -2.0f, fup, fstart);
        VectorMA(fstart, 88.0f, ffwd, fend);
        ftr = gi.trace(fstart, fmins, fmaxs, fend, bot_ent, MASK_SOLID);
        if (ftr.startsolid || ftr.fraction < 1.0f)
        {
            if (xmas && bot_ent->client->weaponstate == WEAPON_READY)
            {
                b->next_weap_switch = 0.0f;
                JB_CombatSelectWeapon(bot_ent, b, dist);
            }
            return;
        }
    }

    if (is_bazooka || is_grenade)
    {
        float min_safe_d = is_cr_throw ? 235.0f : (xmas ? 265.0f : 165.0f);
        qboolean blocked = false;
        if (dist < min_safe_d)
        {
            blocked = true;
        }
        else if (is_cr_throw)
        {
            if (!JB_ThrowArcClear(bot_ent, b->cur_angles, dist))
                blocked = true;
        }
        else
        {
            vec3_t fwd, right, up, mstart, check;
            /* Phase 3 jb_ai_nade_bank: right-hand muzzle hull (+-8u Rockets/Fairies, +-12u Grenades/Molotovs) */
            float hsz = (is_grenade && jb_cb_cvar_on(&jb_cb_ai_nade_bank, "jb_ai_nade_bank")) ? 12.0f : 8.0f;
            vec3_t hmins, hmaxs;
            float clear_d = xmas ? 176.0f : 144.0f;
            trace_t tr;
            VectorSet(hmins, -hsz, -hsz, -hsz);
            VectorSet(hmaxs, hsz, hsz, hsz);
            if (dist - 24.0f < clear_d)
                clear_d = dist - 24.0f;
            if (clear_d < 48.0f)
                clear_d = 48.0f;
            AngleVectors(b->cur_angles, fwd, right, up);
            VectorMA(eye, 10.0f, fwd, mstart);
            VectorMA(mstart, 8.0f, right, mstart);
            VectorMA(mstart, -6.0f, up, mstart);
            tr = gi.trace(eye, hmins, hmaxs, mstart, bot_ent, MASK_SOLID);
            if (tr.startsolid || tr.fraction < 1.0f)
            {
                blocked = true;
            }
            else
            {
                VectorMA(mstart, clear_d, fwd, check);
                tr = gi.trace(mstart, hmins, hmaxs, check, bot_ent, MASK_SOLID);
                if (tr.startsolid || tr.fraction < 1.0f)
                    blocked = true;
            }
        }

        if (blocked)
        {
            if (is_cr_throw && bot_ent->client->weaponstate == WEAPON_READY)
            {
                /* Abort throw cleanly & immediately return to primary gun instead of eating a wall bounce! */
                b->next_weap_switch = 0.0f;
                b->cr_grenade_cooldown = level.time + 5.0f;
                JB_CombatSelectWeapon(bot_ent, b, dist);
            }
            else if (xmas && bot_ent->client->weaponstate == WEAPON_READY)
            {
                /* Close/obstructed Fairy or Snowball: swap immediately to a safe firearm! */
                b->next_weap_switch = 0.0f;
                JB_CombatSelectWeapon(bot_ent, b, (dist < 220.0f) ? dist : 180.0f);
            }
            return;
        }
    }

    if (teamplay && teamplay->value && !((int)dmflags->value & DF_NO_FRIENDLY_FIRE))
    {
        int ff_slot = jb_client_slot(bot_ent);
        vec3_t fwd, check;
        trace_t tr;
        AngleVectors(b->cur_angles, fwd, NULL, NULL);
        VectorMA(eye, dist, fwd, check);
        tr = gi.trace(eye, vec3_origin, vec3_origin, check, bot_ent, MASK_SHOT);
        if (tr.fraction < 0.98f && tr.ent && tr.ent->client && tr.ent != b->enemy &&
            JB_ModIsPlayerAlive(tr.ent) && tr.ent->client->pers.team == bot_ent->client->pers.team)
        {
            b->ff_blocked_time = level.time;
            if (ff_slot >= 0 && ff_slot < MAX_CLIENTS)
            {
                jb_ff_blocked_streak[ff_slot]++;
                /* P3-0c: 2-tick FF hysteresis during an already-active auto spray prevents 1-tick pass-bys
                 * from truncating bursts, while still blocking immediately on shot 1 (WEAPON_READY)! */
                if ((is_cr_auto || is_hmg || is_tommy) &&
                    bot_ent->client->weaponstate == WEAPON_FIRING &&
                    jb_ff_blocked_streak[ff_slot] < 2)
                {
                    /* Continue 1 tick before releasing trigger */
                }
                else
                {
                    return;
                }
            }
            else
            {
                return;
            }
        }
        else if (ff_slot >= 0 && ff_slot < MAX_CLIENTS)
        {
            jb_ff_blocked_streak[ff_slot] = 0;
        }
    }

    /* Release BUTTON_ATTACK cleanly when clip is dry with reserve ammo so Shotgun/Desert/Pistol auto-reload,
     * while NEVER spamming reload_weapon during active reload/drop/activate states! */
    if (bot_ent->client->pers.weapon && !is_pipe && !is_cr_throw)
    {
        int ci = QweryClipIndex(bot_ent->client->pers.weapon);
        if (ci != CLIP_NONE && bot_ent->client->pers.weapon_clip[ci] <= 0)
        {
            if (JB_BotShouldRequestReload(bot_ent, true))
                bot_ent->client->reload_weapon = true;
            else if (bot_ent->client->weaponstate == WEAPON_READY &&
                     !jb_weapon_has_ammo(bot_ent, bot_ent->client->pers.weapon))
                b->next_weap_switch = 0.0f; /* Completely out of ammo -> swap immediately! */
            return;
        }
    }

    {
        qboolean cr_auto_spraying = (is_cr_auto && (bot_ent->client->weaponstate == WEAPON_FIRING ||
                                                    (level.time - b->enemy_first_seen) > react_delay + 0.10f)) ? true : false;
        float yaw_tol = (dist < 280.0f) ? 30.0f : (is_cr_sniper ? 10.0f : (cr_auto_spraying ? 34.0f : 20.0f));
        float pitch_tol = (dist < 280.0f) ? 30.0f : (is_cr_sniper ? 11.0f : (cr_auto_spraying ? 34.0f : 22.0f));
        qboolean ducking_behind_cover = false;

        /* Phase 3C: Crash low-cover crouch latch (0.90-1.40s min hold + 12.0s exit cooldown + 40 Hz 10 Hz trace cache
         * -> cuts Crash crouch taps <= 6/m & shaves 75% of 40 Hz low-cover traces on vip_felicity!) */
#ifdef JB_MOD_CRASH
        if (!is_cr_throw && bot_ent->groundentity && visible_now)
        {
            int lc_slot = jb_client_slot(bot_ent);
            int prev_lc = b->cr_low_cover_state;
            int raw_lc;
            qboolean lc_held = (lc_slot >= 0 && lc_slot < MAX_CLIENTS && level.time < jb_lc_hold_until[lc_slot]) ? true : false;
            if (dt < 0.06f && lc_slot >= 0 && lc_slot < MAX_CLIENTS &&
                jb_lc_cache_enemy[lc_slot] == b->enemy &&
                jb_lc_cache_time[lc_slot] > 0.0f &&
                level.time >= jb_lc_cache_time[lc_slot] &&
                (level.time - jb_lc_cache_time[lc_slot]) < 0.095f &&
                VectorDistance(bot_ent->s.origin, jb_lc_cache_pos[lc_slot]) < 12.0f)
            {
                raw_lc = jb_lc_cache_val[lc_slot];
            }
            else
            {
                raw_lc = JB_CrashClassifyLowCover(bot_ent, b->enemy);
                if (lc_slot >= 0 && lc_slot < MAX_CLIENTS)
                {
                    jb_lc_cache_time[lc_slot] = level.time;
                    jb_lc_cache_val[lc_slot] = raw_lc;
                    jb_lc_cache_enemy[lc_slot] = b->enemy;
                    VectorCopy(bot_ent->s.origin, jb_lc_cache_pos[lc_slot]);
                }
            }
            if (raw_lc == 1 || (prev_lc == 1 && raw_lc == 0 && lc_held))
            {
                if (prev_lc == 1 || level.time >= b->next_crouch_tap_time || b->crouch_until > level.time)
                {
                    if (prev_lc != 1 && lc_slot >= 0 && lc_slot < MAX_CLIENTS)
                        jb_lc_hold_until[lc_slot] = level.time + 0.90f + random() * 0.50f;
                    b->cr_low_cover_state = 1;
                    ucmd->upmove = -400;
                }
                else
                {
                    b->cr_low_cover_state = 0;
                }
            }
            else
            {
                if (prev_lc == 1 && level.time >= b->next_crouch_tap_time)
                    b->next_crouch_tap_time = level.time + 18.0f;
                b->cr_low_cover_state = raw_lc;
                if (raw_lc == 2)
                {
                    /* Waist-high cover blocks crouch, clears standing -> finish full rifle bursts, duck only if low HP! */
                    qboolean mid_burst = (is_cr_auto && bot_ent->client->weaponstate == WEAPON_FIRING &&
                                          lc_slot >= 0 && lc_slot < MAX_CLIENTS &&
                                          jb_cr_burst_start[lc_slot] > 0.0f &&
                                          (level.time - jb_cr_burst_start[lc_slot]) < 0.85f) ? true : false;
                    qboolean hurt_or_low = (bot_ent->health < (mid_burst ? 35 : 45)) ? true : false;
                    if (level.time < b->cr_cover_duck_hold_until)
                    {
                        ucmd->upmove = -400;
                        ducking_behind_cover = true;
                        jb_combat_reset_stuck_hold(bot_ent, b);
                    }
                    else if (hurt_or_low && level.time >= b->cr_cover_peek_until)
                    {
                        b->cr_cover_duck_hold_until = level.time + 0.75f + random() * 0.35f;
                        b->cr_cover_peek_until = b->cr_cover_duck_hold_until + 4.00f + random() * 2.00f;
                        ucmd->upmove = -400;
                        ducking_behind_cover = true;
                        jb_combat_reset_stuck_hold(bot_ent, b);
                    }
                    else if (level.time >= b->cr_cover_peek_until)
                    {
                        b->cr_cover_peek_until = level.time + 1.15f + random() * 0.45f;
                    }
                }
            }
        }
        else
        {
            int lc_slot = jb_client_slot(bot_ent);
            if (b->cr_low_cover_state == 1 && level.time >= b->next_crouch_tap_time)
                b->next_crouch_tap_time = level.time + 18.0f;
            if (!(lc_slot >= 0 && lc_slot < MAX_CLIENTS && b->cr_low_cover_state == 1 &&
                  level.time < jb_lc_hold_until[lc_slot] && bot_ent->groundentity))
                b->cr_low_cover_state = 0;
        }
#endif

        /* Crash sniper settle — ONLY at long range (>= 420u), with 1.2s hysteresis + 12.0s cooldown (zero dyaw flicker!) */
#ifdef JB_MOD_CRASH
        {
            int sn_slot = jb_client_slot(bot_ent);
            qboolean sn_ok = ((is_cr_sniper && dist >= 420.0f) && bot_ent->groundentity &&
                              level.time >= b->cr_sniper_scoot_until &&
                              (level.time - b->last_hurt_time) > 1.25f &&
                              bot_ent->health >= 55 &&
                              b->goal_type != JB_GOAL_RETREAT &&
                              bot_ent->crashType != CRASH_VIP) ? true : false;
            qboolean sn_held = (sn_ok && sn_slot >= 0 && sn_slot < MAX_CLIENTS &&
                                level.time < jb_sniper_crouch_until[sn_slot] && dyaw < 26.0f) ? true : false;
            if (sn_ok && (sn_held || (dyaw < 12.0f && (sn_slot < 0 || level.time >= jb_sniper_crouch_cd[sn_slot]))))
            {
                if (!sn_held && sn_slot >= 0 && sn_slot < MAX_CLIENTS)
                {
                    jb_sniper_crouch_until[sn_slot] = level.time + 1.20f;
                    jb_sniper_crouch_cd[sn_slot] = jb_sniper_crouch_until[sn_slot] + 12.0f;
                }
                ucmd->upmove = -400;
                ucmd->forwardmove = 0;
                ucmd->sidemove = 0;
                jb_combat_reset_stuck_hold(bot_ent, b);
            }
        }
#else
        if ((is_cr_sniper || (is_cr_deagle && dist >= 280.0f)) && bot_ent->groundentity && dyaw < 16.0f &&
            level.time >= b->cr_sniper_scoot_until &&
            (level.time - b->last_hurt_time) > 1.25f &&
            bot_ent->health >= 55 &&
            b->goal_type != JB_GOAL_RETREAT)
        {
            ucmd->upmove = -400;
            ucmd->forwardmove = 0;
            ucmd->sidemove = 0;
            jb_combat_reset_stuck_hold(bot_ent, b);
        }
#endif

        if (!ducking_behind_cover && dyaw < yaw_tol && dpitch < pitch_tol)
        {
            qboolean burst_pause = false;
            float burst_thr = jb_cb_cvar_on(&jb_cb_ai_personas, "jb_ai_personas") ? 0.45f : 0.62f;
            if ((is_cr_auto && dist > 1050.0f) || (!is_hmg && !is_cr_sniper && !is_cr_throw && !is_cr_auto &&
                b->profile.burst_discipline > burst_thr && dist > 520.0f))
            {
                if (level.time > b->burst_on_until)
                {
                    if (level.time < b->burst_off_until)
                        burst_pause = true;
                    else
                    {
                        float bd = is_cr_auto ? (0.28f + 0.24f * b->profile.cr_patience) : b->profile.burst_discipline;
                        if (is_cr_auto)
                        {
                            /* Realistic Crash automatic burst commitment: ~9-13 rounds per burst! */
                            b->burst_on_until = level.time + 1.15f + (1.0f - bd) * 0.45f;
                            b->burst_off_until = b->burst_on_until + 0.14f + bd * 0.10f;
                        }
                        else
                        {
                            b->burst_on_until = level.time + 0.50f + (1.0f - bd) * 0.45f;
                            b->burst_off_until = b->burst_on_until + 0.12f + bd * 0.14f;
                        }
                    }
                }
            }

            if (!burst_pause)
            {
                int bslot = jb_client_slot(bot_ent);
                ucmd->buttons |= BUTTON_ATTACK;
                if (is_cr_auto && bslot >= 0 && bslot < MAX_CLIENTS)
                {
                    if (jb_cr_burst_start[bslot] <= 0.0f || jb_cr_burst_start[bslot] > level.time)
                        jb_cr_burst_start[bslot] = level.time;
                }
                if (is_cr_throw || (corner_bank_shot && is_grenade))
                {
                    int bteam = (teamplay && teamplay->value && bot_ent->client) ? bot_ent->client->pers.team : 0;
                    if (is_cr_throw)
                        b->last_throw_time = level.time;
                    if (bteam == 1 || bteam == 2)
                    {
                        jb_nade_bank_team_time[bteam] = level.time;
                        VectorCopy(aim_pos, jb_nade_bank_team_pos[bteam]);
                    }
                }
            }
            else
            {
                int bslot = jb_client_slot(bot_ent);
                if (bslot >= 0 && bslot < MAX_CLIENTS)
                    jb_cr_burst_start[bslot] = 0.0f;
            }
        }
    }
    (void)is_shotgun;
    (void)is_tommy;
    (void)is_cr_throw;
}

/* =========================================================================
 * Persona Combat Movement: Active Grenade Evasion, Post-Damage Cover Duck,
 * Wounded/Reloading Push, Firefight Crouch-Taps vs. Sustained Crouch-Hold
 * ========================================================================= */
qboolean JB_BotGoalIsRealWeapon(const jb_bot_t *b)
{
    if (!b || b->goal_type != JB_GOAL_ITEM)
        return false;
    if (b->goal_item_idx >= 0 && b->goal_item_idx < jb_nav.num_items)
    {
        const jb_known_item_t *it = &jb_nav.items[b->goal_item_idx];
        if (it->kind == JB_ITEM_HMG)
            return true;
        if (it->kind == JB_ITEM_WEAPON &&
            it->weapon_slot != JB_W_PISTOL && it->weapon_slot != JB_W_PIPE)
            return true;
    }
    if (!b->goal_ent || !b->goal_ent->inuse || !b->goal_ent->classname)
        return false;
    if (strncmp(b->goal_ent->classname, "weapon_", 7) != 0)
        return false;
    if (!strcmp(b->goal_ent->classname, "weapon_pistol") || !strcmp(b->goal_ent->classname, "weapon_crowbar"))
        return false;
    return true;
}

static qboolean jb_evade_enemy_grenade(edict_t *bot_ent, jb_bot_t *b, usercmd_t *ucmd)
{
    int i;
    edict_t *threat = NULL;
    qboolean threat_is_rocket = false;
    float best_d = jb_is_xmas() ? 440.0f : 340.0f;
    qboolean xmas = jb_is_xmas();

    if (!bot_ent || !b)
        return false;

    jb_refresh_proj_cache();

    for (i = 0; i < jb_proj_count; i++)
    {
        edict_t *e = jb_proj_ents[i];
        float d;
        qboolean is_own = false;
        qboolean is_rocket = false;
        if (!e || !e->inuse || !e->classname)
            continue;
        is_rocket = (strcmp(e->classname, "rocket") == 0) ? true : false;
        if (e->owner == bot_ent)
        {
            if (is_rocket)
                continue;
            is_own = true;
            /* Evade our own freshly thrown / short-bounced grenade or molotov! */
            if ((level.time - b->last_throw_time) > 2.2f && VectorLength(e->velocity) > 380.0f)
                continue;
        }
        else if (teamplay && teamplay->value && e->owner && e->owner->client &&
                 e->owner->client->pers.team == bot_ent->client->pers.team)
        {
            continue;
        }
        d = VectorDistance(bot_ent->s.origin, e->s.origin);
        if (is_rocket)
        {
            vec3_t to_me, rvel;
            float rspd, max_rd = xmas ? 440.0f : 340.0f;
            if (d > max_rd)
                continue;
            VectorSubtract(bot_ent->s.origin, e->s.origin, to_me);
            VectorNormalize(to_me);
            VectorCopy(e->velocity, rvel);
            rspd = VectorNormalize(rvel);
            if (rspd < 80.0f || DotProduct(rvel, to_me) < 0.52f)
                continue;
        }
        else
        {
            if (is_own && d > 220.0f)
                continue;
            if (d > 265.0f)
                continue;
        }
        if (d < best_d && gi.inPVS(bot_ent->s.origin, e->s.origin))
        {
            best_d = d;
            threat = e;
            threat_is_rocket = is_rocket;
        }
    }

    if (threat)
    {
        vec3_t away, fwd, right, test_end;
        if (threat_is_rocket)
        {
            /* Step perpendicular to incoming rocket / Xmas Homing Fairy flight line! */
            vec3_t rvel, lat;
            float side = (b->strafe_dir >= 0.0f) ? 1.0f : -1.0f;
            VectorSet(rvel, threat->velocity[0], threat->velocity[1], 0.0f);
            if (VectorLength(rvel) < 8.0f)
            {
                VectorSubtract(bot_ent->s.origin, threat->s.origin, rvel);
                rvel[2] = 0.0f;
            }
            if (VectorLength(rvel) < 4.0f)
                VectorSet(rvel, 1.0f, 0.0f, 0.0f);
            else
                VectorNormalize(rvel);
            VectorSet(lat, -rvel[1] * side, rvel[0] * side, 0.0f);
            VectorMA(bot_ent->s.origin, 56.0f, lat, test_end);
            if (!JB_NavPointDropHazardous(bot_ent, test_end) &&
                !JB_NavPointNearFire(test_end, 68.0f, NULL, NULL))
            {
                VectorCopy(lat, away);
            }
            else
            {
                VectorNegate(lat, lat);
                VectorMA(bot_ent->s.origin, 56.0f, lat, test_end);
                if (!JB_NavPointDropHazardous(bot_ent, test_end) &&
                    !JB_NavPointNearFire(test_end, 68.0f, NULL, NULL))
                    VectorCopy(lat, away);
                else
                    return false;
            }
        }
        else
        {
            VectorSubtract(bot_ent->s.origin, threat->s.origin, away);
            away[2] = 0.0f;
            if (VectorLength(away) < 4.0f)
                VectorSet(away, 1.0f, 0.0f, 0.0f);
            else
                VectorNormalize(away);
            /* Don't evade straight off a lethal drop, trigger_hurt pit, or into fire! */
            VectorMA(bot_ent->s.origin, 52.0f, away, test_end);
            if (JB_NavPointDropHazardous(bot_ent, test_end) ||
                JB_NavPointNearFire(test_end, 68.0f, NULL, NULL))
            {
                vec3_t lat;
                VectorSet(lat, -away[1], away[0], 0.0f);
                VectorMA(bot_ent->s.origin, 52.0f, lat, test_end);
                if (!JB_NavPointDropHazardous(bot_ent, test_end) &&
                    !JB_NavPointNearFire(test_end, 68.0f, NULL, NULL))
                {
                    VectorCopy(lat, away);
                }
                else
                {
                    VectorNegate(lat, lat);
                    VectorMA(bot_ent->s.origin, 52.0f, lat, test_end);
                    if (!JB_NavPointDropHazardous(bot_ent, test_end) &&
                        !JB_NavPointNearFire(test_end, 68.0f, NULL, NULL))
                        VectorCopy(lat, away);
                    else
                        return false;
                }
            }
        }
        AngleVectors(b->cur_angles, fwd, right, NULL);
        fwd[2] = 0.0f; VectorNormalize(fwd);
        right[2] = 0.0f; VectorNormalize(right);
        ucmd->forwardmove = (short)(DotProduct(away, fwd) * 380.0f);
        ucmd->sidemove = (short)(DotProduct(away, right) * 380.0f);
        if (bot_ent->groundentity && ucmd->upmove > 0)
            ucmd->upmove = 0;
        return true;
    }
    return false;
}

static qboolean jb_combat_pos_unsafe(edict_t *bot_ent, jb_bot_t *b, const vec3_t end_pos)
{
    vec3_t down;
    trace_t dtr;
    if (!bot_ent)
        return false;
    if (JB_NavPointDropHazardous(bot_ent, end_pos))
        return true;
    if (!JB_ShouldBraveFire(bot_ent, b) && JB_NavPointNearFire(end_pos, 72.0f, NULL, NULL))
        return true;
    if (bot_ent->waterlevel >= 2 ||
        (bot_ent->waterlevel == 1 && !JB_NavPointWaterIsShallow(bot_ent->s.origin, NULL, NULL)))
        return false;
    if (gi.pointcontents((vec_t *)end_pos) & MASK_WATER)
    {
        if (!JB_NavPointWaterIsShallow(end_pos, NULL, NULL))
            return true;
        return false;
    }
    VectorSet(down, end_pos[0], end_pos[1], end_pos[2] - 140.0f);
    dtr = gi.trace((vec_t *)end_pos, tv(-10.0f, -10.0f, -2.0f), tv(10.0f, 10.0f, 2.0f),
                   down, bot_ent, MASK_SOLID | MASK_WATER);
    if ((dtr.contents & MASK_WATER) || (gi.pointcontents(dtr.endpos) & MASK_WATER))
    {
        if (!JB_NavPointWaterIsShallow(dtr.endpos, NULL, NULL))
            return true;
    }
    return false;
}

#ifdef JB_MOD_CRASH
static qboolean jb_combat_at_vip_jump_portal(const edict_t *bot_ent, const jb_bot_t *b)
{
    int vz, vk;
    if (!bot_ent || !b || b->goal_type != JB_GOAL_CR_VIP_ESCAPE)
        return false;
    for (vz = 0; vz < jb_nav.num_cr_vip_zones; vz++)
    {
        if (!jb_nav.cr_vip_zones[vz].enclosed)
            continue;
        for (vk = 0; vk < jb_nav.cr_vip_zones[vz].num_entries; vk++)
        {
            if (jb_nav.cr_vip_zones[vz].entry_needs_jump[vk])
            {
                float dx = bot_ent->s.origin[0] - jb_nav.cr_vip_zones[vz].entry_pos[vk][0];
                float dy = bot_ent->s.origin[1] - jb_nav.cr_vip_zones[vz].entry_pos[vk][1];
                if (dx * dx + dy * dy < 140.0f * 140.0f)
                    return true;
            }
        }
    }
    return false;
}
#endif

void JB_CombatMoveModifier(edict_t *bot_ent, jb_bot_t *b, float dt, usercmd_t *ucmd)
{
    float dist, pref_dist, agg;
    qboolean evasive_flee = false;
    qboolean underarmed = false;
    qboolean grabbing_weapon = false;
    qboolean grabbing_dropped_bag = false;
    qboolean chasing_raider = false;
    qboolean is_cr_throw = false;

    if (JB_IsExplorePacifist() || !JB_BehavEnabled(JB_BEHAV_MOVE) || !JB_BehavEnabled(JB_BEHAV_FIRE) || b->cr_planting || b->cr_defusing)
        return;

    if (bot_ent->client && bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name)
    {
        const char *wn = bot_ent->client->pers.weapon->pickup_name;
        if (!Q_stricmp(wn, "grenade") || !Q_stricmp(wn, "molotov"))
            is_cr_throw = true;
    }

    /* Active enemy grenade / molotov / rocket / Xmas Fairy evasion overrides normal strafe! */
    if (JB_BehavEnabled(JB_BEHAV_DODGE) && jb_evade_enemy_grenade(bot_ent, b, ucmd))
    {
        b->human_urgent_evade = true;
        return;
    }

    if (!b->enemy)
        return;

    /* Finish/hold an active tactical cover duck even if LOS just broke behind the cover corner! */
    if (b->enemy_lost_time > 0.0f)
    {
        float lost_age = level.time - b->enemy_lost_time;
#ifdef JB_MOD_CRASH
        /* Airtight Crash combat jump suppression during brief 1.2s enemy_lost_time gaps,
         * exempting ONLY active JB_EDGE_JUMP/TRICK launches & enclosed VIP jump portals (<140u)! */
        if (lost_age < 1.2f && bot_ent->groundentity && ucmd->upmove > 0 && b->stuck_stage < 2 &&
            bot_ent->waterlevel == 0 && (b->ladder_time <= 0.0f || (level.time - b->ladder_time) > 0.20f) &&
            !b->air_jumping && b->trick_phase == JB_TPHASE_NONE &&
            !jb_combat_at_vip_jump_portal(bot_ent, b))
        {
            ucmd->upmove = 0;
        }
#endif
        if (!is_cr_throw && bot_ent->groundentity && lost_age < 1.5f &&
            b->escape_until <= level.time && b->stuck_accum <= 0.30f &&
            bot_ent->waterlevel == 0 && !b->water_escape_active)
        {
            if (level.time < b->cover_duck_until)
            {
                vec3_t to_cov, fwd, right;
                float cov_d;
                b->human_urgent_evade = true;
                VectorSubtract(b->cover_duck_pos, bot_ent->s.origin, to_cov);
                to_cov[2] = 0.0f;
                cov_d = VectorLength(to_cov);
                if (cov_d > 20.0f)
                {
                    VectorNormalize(to_cov);
                    AngleVectors(b->cur_angles, fwd, right, NULL);
                    fwd[2] = 0.0f; VectorNormalize(fwd);
                    right[2] = 0.0f; VectorNormalize(right);
                    ucmd->forwardmove = (short)(DotProduct(to_cov, fwd) * 340.0f);
                    ucmd->sidemove = (short)(DotProduct(to_cov, right) * 340.0f);
                }
                else
                {
#ifdef JB_MOD_CRASH
                    ucmd->forwardmove = 0;
                    ucmd->sidemove = 0;
                    ucmd->upmove = -400;
                    jb_combat_reset_stuck_hold(bot_ent, b);
#endif
                }
            }
#ifdef JB_MOD_CRASH
            else if (level.time < b->cr_cover_duck_hold_until)
            {
                ucmd->forwardmove = 0;
                ucmd->sidemove = 0;
                ucmd->upmove = -400;
                jb_combat_reset_stuck_hold(bot_ent, b);
            }
#endif
            /* Phase 3 jb_ai_micro: PEEK_HOLD shoulder-peek micro-tactic when enemy briefly steps behind cover
             * (0.12s < lost_age < 1.8s, verified safe via JB_NavIsSafeCoverStep; honors hurt_react_until & defuse!) */
            else if (jb_cb_cvar_on(&jb_cb_ai_micro, "jb_ai_micro") &&
                     level.time >= b->hurt_react_until &&
                     lost_age > 0.12f && lost_age < 1.8f &&
                     b->goal_type != JB_GOAL_RETREAT &&
                     b->goal_type != JB_GOAL_CR_DEFUSE &&
                     b->goal_type != JB_GOAL_CR_VIP_ESCAPE)
            {
                int mslot = jb_client_slot(bot_ent);
                float d_last = VectorDistance(bot_ent->s.origin, b->enemy_last_pos);
                if (mslot >= 0 && mslot < MAX_CLIENTS && d_last >= 220.0f && d_last <= 850.0f)
                {
                    jb_micro_state_t *ms = &jb_micro_states[mslot];
                    if (level.time >= ms->state_until && level.time >= ms->repeek_cd)
                    {
                        vec3_t to_e, right_e, cand;
                        float side = (ms->peek_side != 0.0f) ? -ms->peek_side : ((b->strafe_dir >= 0.0f) ? 1.0f : -1.0f);
                        VectorSubtract(b->enemy_last_pos, bot_ent->s.origin, to_e);
                        to_e[2] = 0.0f;
                        if (VectorNormalize(to_e) > 1.0f)
                        {
                            VectorSet(right_e, -to_e[1], to_e[0], 0.0f);
                            VectorMA(bot_ent->s.origin, side * 38.0f, right_e, cand);
                            if (JB_NavIsSafeCoverStep(bot_ent, cand))
                            {
                                ms->mode = JB_MICRO_PEEK_HOLD;
                                ms->peek_side = side;
                                VectorCopy(cand, ms->step_pos);
                                ms->state_until = level.time + 0.35f + random() * 0.25f;
                                ms->repeek_cd = ms->state_until + 0.45f + random() * 0.40f;
                            }
                        }
                    }
                    if (ms->mode == JB_MICRO_PEEK_HOLD && level.time < ms->state_until)
                    {
                        vec3_t to_p, fwd_m, right_m;
                        VectorSubtract(ms->step_pos, bot_ent->s.origin, to_p);
                        to_p[2] = 0.0f;
                        if (VectorLength(to_p) > 8.0f)
                        {
                            VectorNormalize(to_p);
                            AngleVectors(b->cur_angles, fwd_m, right_m, NULL);
                            fwd_m[2] = 0.0f; VectorNormalize(fwd_m);
                            right_m[2] = 0.0f; VectorNormalize(right_m);
                            ucmd->forwardmove = (short)(DotProduct(to_p, fwd_m) * 260.0f);
                            ucmd->sidemove = (short)(DotProduct(to_p, right_m) * 280.0f);
                        }
                    }
                }
            }
        }
        return;
    }

    /* Enemy only visible through unbreakable worldspawn glass -> keep full A* nav movement around glass! */
    if (JB_CombatShotBlockedByWorldGlassCached(bot_ent, b, b->enemy))
        return;

#ifdef JB_MOD_CRASH
    /* Keep sniper settled ONLY on long sightlines (>= 420u) when not shoot-and-scooting, hurt, or retreating! */
    if (bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name &&
        (!strcmp(bot_ent->client->pers.weapon->pickup_name, "awsm") ||
         !strcmp(bot_ent->client->pers.weapon->pickup_name, "msg90")) &&
        VectorDistance(bot_ent->s.origin, b->enemy->s.origin) >= 420.0f && bot_ent->groundentity &&
        level.time >= b->cr_sniper_scoot_until &&
        (level.time - b->last_hurt_time) > 1.25f &&
        bot_ent->health >= 55 &&
        b->goal_type != JB_GOAL_RETREAT)
    {
        if (ucmd->upmove > 0)
            ucmd->upmove = 0;
        jb_combat_reset_stuck_hold(bot_ent, b);
        return;
    }
#endif

    if (!JB_BehavEnabled(JB_BEHAV_DODGE))
        return;

#ifdef JB_MOD_CRASH
    /* Phase 4A P4-0b: Suppress mid-spray Crash combat jumps even at stuck_stage == 2 unless stuck_accum >= 2.20s! */
    if (bot_ent->groundentity && ucmd->upmove > 0 && b->stuck_accum < 2.20f &&
        bot_ent->waterlevel == 0 && (b->ladder_time <= 0.0f || (level.time - b->ladder_time) > 0.20f) &&
        !jb_combat_at_vip_jump_portal(bot_ent, b) &&
        b->enemy && b->enemy->inuse && b->enemy_lost_time <= 0.0f &&
        ((ucmd->buttons & BUTTON_ATTACK) || (b->enemy_seen_time > 0.0f && (level.time - b->enemy_seen_time) < 0.35f)))
    {
        ucmd->upmove = 0;
    }
#endif

    if (b->escape_until > level.time || b->stuck_accum > 0.30f || b->air_jumping ||
        b->trick_phase != JB_TPHASE_NONE ||
        b->water_escape_active ||
        bot_ent->waterlevel >= 2 ||
        (bot_ent->waterlevel == 1 && !JB_NavPointWaterIsShallow(bot_ent->s.origin, NULL, NULL)) ||
        (b->ladder_time > 0.0f && (level.time - b->ladder_time) <= 0.15f) ||
        (b->waterjump_time > 0.0f && (level.time - b->waterjump_time) <= 0.15f))
        return;

    /* Carbon Gate 1 C-1: Clear non-essential JB_NavSteer upmove > 0 during grounded active combat
     * so Crash combat jumps stay <= 2.5/min (10/40 Hz invariant)! */
    if (bot_ent->groundentity && ucmd->upmove > 0)
    {
#ifdef JB_MOD_CRASH
        if (!jb_combat_at_vip_jump_portal(bot_ent, b))
            ucmd->upmove = 0;
#else
        if (b->goal_type != JB_GOAL_ITEM)
            ucmd->upmove = 0;
#endif
    }

    /* Phase 3 jb_ai_micro: RETREAT_COVER check — forbidden during < 10s Crash bomb-defuse crunch
     * and never aborts an active Crash auto burst (< 0.85s) unless < 35 HP or reloading! */
#ifdef JB_MOD_CRASH
    if (!is_cr_throw)
    {
        int rslot = jb_client_slot(bot_ent);
        qboolean defuse_crunch = (b->goal_type == JB_GOAL_CR_DEFUSE && level.bomb_activated &&
                                  b->goal_ent && b->goal_ent->inuse && b->goal_ent->armframe > 0 &&
                                  (60.0f - (float)(level.framenum - b->goal_ent->armframe) * FRAMETIME) < 10.0f)
                                 ? true : false;
        qboolean reloading_now = (bot_ent->client->weaponstate == WEAPON_RELOADING ||
                                  bot_ent->client->weaponstate == WEAPON_RELOAD_CYCLE ||
                                  bot_ent->client->weaponstate == WEAPON_RELOADING_SPISTOL) ? true : false;
        qboolean mid_burst = (bot_ent->client->weaponstate == WEAPON_FIRING &&
                              rslot >= 0 && rslot < MAX_CLIENTS &&
                              jb_cr_burst_start[rslot] > 0.0f &&
                              (level.time - jb_cr_burst_start[rslot]) < 0.85f) ? true : false;
        qboolean hurt_caution = (bot_ent->health < (mid_burst ? 35 : 44)) ? true : false;

        if (!defuse_crunch && (reloading_now || hurt_caution) && bot_ent->groundentity)
        {
            /* Behind waist-high cover already -> duck cleanly behind it while reloading/recovering! */
            if (b->cr_low_cover_state == 2)
            {
                if (rslot >= 0 && rslot < MAX_CLIENTS)
                    jb_micro_states[rslot].mode = JB_MICRO_RETREAT_COVER;
                ucmd->forwardmove = 0;
                ucmd->sidemove = 0;
                ucmd->upmove = -400;
                jb_combat_reset_stuck_hold(bot_ent, b);
                return;
            }
            if (level.time >= b->cover_duck_until)
            {
                vec3_t cov;
                if (JB_CrashFindNearbyCover(bot_ent, b->enemy, cov) &&
                    (!jb_cb_cvar_on(&jb_cb_ai_micro, "jb_ai_micro") || JB_NavIsSafeCoverStep(bot_ent, cov)))
                {
                    VectorCopy(cov, b->cover_duck_pos);
                    b->cover_duck_until = level.time + (reloading_now ? 1.25f : 1.00f);
                    b->cr_cautious_until = level.time + 1.8f;
                    b->human_urgent_evade = true;
                    if (rslot >= 0 && rslot < MAX_CLIENTS)
                        jb_micro_states[rslot].mode = JB_MICRO_RETREAT_COVER;
                }
            }
        }
    }
#endif

    if (!is_cr_throw && level.time < b->cover_duck_until)
    {
        vec3_t to_cov, fwd, right;
        float cov_d;
        b->human_urgent_evade = true;
        VectorSubtract(b->cover_duck_pos, bot_ent->s.origin, to_cov);
        to_cov[2] = 0.0f;
        cov_d = VectorLength(to_cov);
        if (cov_d > 20.0f)
        {
            VectorNormalize(to_cov);
            AngleVectors(b->cur_angles, fwd, right, NULL);
            fwd[2] = 0.0f; VectorNormalize(fwd);
            right[2] = 0.0f; VectorNormalize(right);
            ucmd->forwardmove = (short)(DotProduct(to_cov, fwd) * 340.0f);
            ucmd->sidemove = (short)(DotProduct(to_cov, right) * 340.0f);
            return;
        }
#ifdef JB_MOD_CRASH
        else if (bot_ent->groundentity)
        {
            /* Reached cover corner -> stay crouched behind it while reloading / hurt! */
            ucmd->forwardmove = 0;
            ucmd->sidemove = 0;
            ucmd->upmove = -400;
            jb_combat_reset_stuck_hold(bot_ent, b);
            return;
        }
#endif
    }

#ifdef JB_MOD_CRASH
    /* Behind low cover where crouched eye clears obstacle -> hold position crouched & fire! */
    if (!is_cr_throw && b->cr_low_cover_state == 1 && bot_ent->groundentity && (level.time - b->ff_blocked_time) > 0.45f)
    {
        ucmd->forwardmove = 0;
        ucmd->sidemove = (short)(ucmd->sidemove * 0.25f);
        ucmd->upmove = -400;
        jb_combat_reset_stuck_hold(bot_ent, b);
        return;
    }

    /* Friendly-fire lane blocked by a teammate -> brisk lateral sidestep to open clear shot! */
    if ((level.time - b->ff_blocked_time) <= 0.45f && bot_ent->groundentity)
    {
        ucmd->sidemove = (short)(b->strafe_dir * 270.0f);
        return;
    }
#endif

    dist = VectorDistance(bot_ent->s.origin, b->enemy->s.origin);
    underarmed = !JB_BotHasRealWeapon(bot_ent);
    grabbing_weapon = (underarmed && JB_BotGoalIsRealWeapon(b) &&
                       VectorDistance(bot_ent->s.origin, b->goal_pos) < 900.0f) ? true : false;
    grabbing_dropped_bag = (jb_combat_is_bagman() && b->goal_type == JB_GOAL_ITEM &&
                            b->goal_ent && b->goal_ent->inuse && b->goal_ent->currentcash < 0 &&
                            bot_ent->client->pers.bagcash < MAX_BAGCASH_PLAYER &&
                            VectorDistance(bot_ent->s.origin, b->goal_pos) < 720.0f) ? true : false;
    chasing_raider = (jb_combat_is_bagman() && b->enemy->client && b->enemy->client->pers.bagcash > 0 &&
                      !grabbing_weapon && !grabbing_dropped_bag &&
                      (b->goal_type == JB_GOAL_BM_INTERCEPT ||
                       (bot_ent->client->pers.bagcash == 0 && b->goal_type != JB_GOAL_BM_DEPOSIT))) ? true : false;

    if (grabbing_weapon)
    {
        /* Keep 100% of JB_NavSteer's full-speed velocity straight onto the nearby weapon —
         * never stall, backpedal, or strafe-duel with a Pistol while a real gun is right there! */
        return;
    }
    if (grabbing_dropped_bag && dist > 130.0f)
        evasive_flee = true;
    if (underarmed && !chasing_raider && dist > 150.0f)
    {
        int eslot = jb_client_slot(b->enemy);
        qboolean enemy_hurt_by_us = (eslot >= 0 &&
                                     b->recent_dmg_dealt[eslot] >= 65.0f &&
                                     (level.time - b->recent_dmg_time[eslot]) < 4.5f) ? true : false;
        if (!enemy_hurt_by_us)
            evasive_flee = true;
    }

    if (b->goal_type == JB_GOAL_RETREAT)
    {
        evasive_flee = true;
        b->human_urgent_evade = true;
    }

    if (JB_BotShouldCarrierDisengage(bot_ent, b, dist, false))
        evasive_flee = true;
#ifdef JB_MOD_CRASH
    /* VIP moves evasively behind cover/allies rather than strafe-dueling riflemen in the open */
    if (bot_ent->crashType == CRASH_VIP && dist > 160.0f)
        evasive_flee = true;
    else if (b->goal_type == JB_GOAL_CR_DEFUSE && VectorDistance(bot_ent->s.origin, b->goal_pos) < 480.0f && dist > 200.0f)
        evasive_flee = true;
    else if (b->goal_type == JB_GOAL_CR_PLANT && VectorDistance(bot_ent->s.origin, b->goal_pos) < 420.0f && dist > 220.0f)
        evasive_flee = true;
#endif
    if (bot_ent->health < (int)b->profile.retreat_hp && b->goal_type == JB_GOAL_ITEM)
        evasive_flee = true;
    if (evasive_flee && b->goal_type == JB_GOAL_BM_INTERCEPT && bot_ent->client->pers.bagcash == 0 && bot_ent->health >= 25)
        evasive_flee = false;

    /* Flip strafe direction with persona's demo-mined strafe frequency (capped to realistic human ADAD cadence!) */
    if (b->strafe_dir == 0.0f)
        b->strafe_dir = (random() < 0.5f) ? -1.0f : 1.0f;
    if (level.time >= b->next_strafe_flip)
    {
        float freq = b->profile.strafe_freq > 0.30f ? b->profile.strafe_freq : 0.50f;
        float period, hold;
        if (freq > 1.35f) freq = 1.35f;
        period = 1.05f / freq;
        hold = period * (0.68f + random() * 0.64f);
        if (hold < 0.44f) hold = 0.44f;
        if (hold > 1.45f) hold = 1.45f;
        if (b->last_strafe_flip_time <= 0.0f || (level.time - b->last_strafe_flip_time) >= 0.42f)
        {
            b->strafe_dir = (b->strafe_dir >= 0.0f) ? -1.0f : 1.0f;
            b->last_strafe_flip_time = level.time;
        }
        b->next_strafe_flip = level.time + hold;
    }

    if (evasive_flee)
    {
        vec3_t fwd, right, check_end;
        trace_t str;
        AngleVectors(b->cur_angles, fwd, right, NULL);
        fwd[2] = 0.0f; VectorNormalize(fwd);
        right[2] = 0.0f; VectorNormalize(right);

        VectorMA(bot_ent->s.origin, b->strafe_dir * 52.0f, right, check_end);
        str = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, check_end, bot_ent, MASK_PLAYERSOLID);
        if (jb_combat_pos_unsafe(bot_ent, b, str.endpos))
            str.fraction = 0.0f;

        if (grabbing_weapon)
        {
            if (str.fraction > 0.72f)
                ucmd->sidemove = (short)(ucmd->sidemove * 0.85f + b->strafe_dir * 60.0f);
            return;
        }
        if (underarmed && dist < 380.0f && ucmd->forwardmove > 120)
        {
            vec3_t to_e;
            VectorSubtract(b->enemy->s.origin, bot_ent->s.origin, to_e);
            to_e[2] = 0.0f; VectorNormalize(to_e);
            if (DotProduct(fwd, to_e) > 0.55f &&
                (b->goal_type != JB_GOAL_ITEM || VectorDistance(bot_ent->s.origin, b->goal_pos) > 280.0f))
            {
                vec3_t back_end;
                trace_t btr;
                VectorMA(bot_ent->s.origin, -56.0f, fwd, back_end);
                btr = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, back_end, bot_ent, MASK_PLAYERSOLID);
                if (jb_combat_pos_unsafe(bot_ent, b, btr.endpos))
                    btr.fraction = 0.0f;
                ucmd->forwardmove = (btr.fraction > 0.65f) ? (short)(-240.0f * b->profile.move_pace) : 0;
                if (str.fraction > 0.65f)
                    ucmd->sidemove = (short)(b->strafe_dir * 250.0f * b->profile.move_pace);
                return;
            }
        }
        if (str.fraction > 0.72f && ((float)ucmd->sidemove * b->strafe_dir) >= -60.0f)
            ucmd->sidemove = (short)(ucmd->sidemove * 0.75f + b->strafe_dir * 110.0f);
        return;
    }

#ifdef JB_MOD_CRASH
    agg = (bot_ent->crashType == CRASH_VIP) ? b->profile.cr_vip_aggression : b->profile.cr_aggression;
#else
    agg = (teamplay && teamplay->value) ? b->profile.aggression : b->profile.dm_aggression;
#endif
    pref_dist = b->profile.engage_dist;
    if (bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name)
    {
        const char *wn = bot_ent->client->pers.weapon->pickup_name;
        if (!strcmp(wn, "Shotgun")) pref_dist = b->profile.dist_shotgun;
        else if (!strcmp(wn, "FlameThrower") || !strcmp(wn, "FreezeThrower")) pref_dist = 180.0f;
        else if (!strcmp(wn, "Pipe") || !strcmp(wn, "Crowbar")) pref_dist = 48.0f;
        else if (!strcmp(wn, "Bazooka")) pref_dist = b->profile.dist_bazooka;
        else if (!strcmp(wn, "Heavy machinegun")) pref_dist = b->profile.dist_hmg;
        else if (!strcmp(wn, "Tommygun")) pref_dist = b->profile.dist_tommy;
        else if (!strcmp(wn, "awsm") || !strcmp(wn, "msg90")) pref_dist = 760.0f;
        else if (!strcmp(wn, "m4a1") || !strcmp(wn, "dragunov")) pref_dist = 520.0f;
        else if (!strcmp(wn, "mp5") || !strcmp(wn, "uzi")) pref_dist = 340.0f;
        else if (!strcmp(wn, "desert")) pref_dist = 360.0f;
    }
    pref_dist *= (1.20f - agg * 0.42f);

    /* Fair push instinct for aggressive personas: only on damage we dealt recently or close audible reload (<= 260u inPHS)! */
    if (agg >= 0.52f)
    {
        int eslot = jb_client_slot(b->enemy);
        qboolean hurt_by_us = (eslot >= 0 &&
                               b->recent_dmg_dealt[eslot] >= 55.0f &&
                               (level.time - b->recent_dmg_time[eslot]) < 4.5f) ? true : false;
        qboolean heard_reload = (b->enemy->client->weaponstate == WEAPON_RELOADING &&
                                 dist <= 260.0f && JB_InPHS(bot_ent->s.origin, b->enemy->s.origin)) ? true : false;
        if (hurt_by_us || heard_reload)
            pref_dist *= 0.72f;
    }

    {
        vec3_t fwd, right, check_end, opp_end, to_enemy_v;
        trace_t tr, tr_opp;
        float strafe_amp, cur_f, opp_f;
        qboolean raider_fleeing = false;
        qboolean splash_weap = false;
        AngleVectors(b->cur_angles, fwd, right, NULL);
        fwd[2] = 0.0f; VectorNormalize(fwd);
        right[2] = 0.0f; VectorNormalize(right);

        if (chasing_raider)
        {
            VectorSubtract(b->enemy->s.origin, bot_ent->s.origin, to_enemy_v);
            to_enemy_v[2] = 0.0f;
            if (VectorLength(to_enemy_v) > 8.0f)
            {
                VectorNormalize(to_enemy_v);
                if (DotProduct(b->enemy->velocity, to_enemy_v) > 45.0f)
                    raider_fleeing = true;
            }
            if (bot_ent->client->pers.weapon && bot_ent->client->pers.weapon->pickup_name &&
                (!strcmp(bot_ent->client->pers.weapon->pickup_name, "Bazooka") ||
                 !strcmp(bot_ent->client->pers.weapon->pickup_name, "Grenade Launcher")))
                splash_weap = true;
        }

        /* Active bag-raider pursuit: keep JB_NavSteer's full-speed chase sprint through doorways
         * instead of slowing down or strafe-dueling while the thief escapes! */
        if (chasing_raider && (raider_fleeing || (b->goal_type == JB_GOAL_BM_INTERCEPT && dist > 150.0f)))
        {
            if (b->goal_type == JB_GOAL_BM_INTERCEPT)
            {
                if (ucmd->forwardmove > 140 && ucmd->forwardmove < 380)
                    ucmd->forwardmove = 380;
            }
            else
            {
                VectorMA(bot_ent->s.origin, 56.0f, fwd, check_end);
                tr = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, check_end, bot_ent, MASK_PLAYERSOLID);
                if (tr.fraction > 0.65f && !jb_combat_pos_unsafe(bot_ent, b, tr.endpos))
                    ucmd->forwardmove = 380;
            }
            /* Light dodge weave ONLY when it doesn't fight path steering around corners */
            VectorMA(bot_ent->s.origin, b->strafe_dir * 52.0f, right, check_end);
            tr = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, check_end, bot_ent, MASK_PLAYERSOLID);
            if (tr.fraction > 0.75f && !jb_combat_pos_unsafe(bot_ent, b, tr.endpos) &&
                ((float)ucmd->sidemove * b->strafe_dir) >= -40.0f && abs((int)ucmd->sidemove) < 120)
            {
                ucmd->sidemove = (short)(ucmd->sidemove * 0.70f + b->strafe_dir * 95.0f);
            }
        }
        else
        {
            VectorMA(bot_ent->s.origin, b->strafe_dir * 64.0f, right, check_end);
            tr = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, check_end, bot_ent, MASK_PLAYERSOLID);
            cur_f = jb_combat_pos_unsafe(bot_ent, b, tr.endpos) ? 0.0f : tr.fraction;

            VectorMA(bot_ent->s.origin, -b->strafe_dir * 64.0f, right, opp_end);
            tr_opp = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, opp_end, bot_ent, MASK_PLAYERSOLID);
            opp_f = jb_combat_pos_unsafe(bot_ent, b, tr_opp.endpos) ? 0.0f : tr_opp.fraction;

            strafe_amp = 185.0f + b->profile.strafe_freq * 80.0f;
            if (strafe_amp > 320.0f) strafe_amp = 320.0f;

            if (cur_f < 0.65f)
            {
                if (opp_f >= 0.65f &&
                    (b->last_strafe_flip_time <= 0.0f || (level.time - b->last_strafe_flip_time) >= 0.42f))
                {
                    b->strafe_dir = -b->strafe_dir;
                    b->last_strafe_flip_time = level.time;
                    b->next_strafe_flip = level.time + 0.65f + random() * 0.35f;
                    ucmd->sidemove = (short)(b->strafe_dir * strafe_amp * b->profile.move_pace);
                }
                else
                {
                    /* Pinched between tight walls/ledges or just reversed -> hold steady instead of vibrating! */
                    ucmd->sidemove = 0;
                }
            }
            else
            {
                ucmd->sidemove = (short)(b->strafe_dir * strafe_amp * b->profile.move_pace);
            }

            if (((!chasing_raider && dist < pref_dist * 0.62f && pref_dist > 140.0f) ||
                 (chasing_raider && splash_weap && dist < 120.0f)) ||
                (b->last_throw_time > 0.0f && (level.time - b->last_throw_time) < 1.5f && dist < 440.0f))
            {
                VectorMA(bot_ent->s.origin, -56.0f, fwd, check_end);
                tr = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, check_end, bot_ent, MASK_PLAYERSOLID);
                ucmd->forwardmove = (tr.fraction > 0.65f && !jb_combat_pos_unsafe(bot_ent, b, tr.endpos))
                    ? (short)(-220.0f * b->profile.move_pace) : 0;
            }
            else if (chasing_raider || dist > pref_dist * 1.22f)
            {
                qboolean hold_cash = false;
                if (!chasing_raider && teamplay && teamplay->value && bot_ent->client)
                {
                    float thr = b->profile.bm_deposit_threshold;
                    if (thr < 30.0f) thr = 30.0f;
                    if (thr > 60.0f) thr = 60.0f;
                    if (bot_ent->client->pers.bagcash > 0 ||
                        (float)JB_BotTotalCash(bot_ent) >= thr)
                    {
                        hold_cash = true;
                    }
                }
                if (!hold_cash)
                {
                    VectorMA(bot_ent->s.origin, 56.0f, fwd, check_end);
                    tr = gi.trace(bot_ent->s.origin, bot_ent->mins, bot_ent->maxs, check_end, bot_ent, MASK_PLAYERSOLID);
                    ucmd->forwardmove = (tr.fraction > 0.65f && !jb_combat_pos_unsafe(bot_ent, b, tr.endpos))
                        ? (short)(chasing_raider ? 360 : (int)((230.0f + agg * 90.0f) * b->profile.move_pace)) : 0;
                }
            }
        }
    }

    /* Never crouch just because a grenade/molotov is selected in Crash! */
    if (is_cr_throw)
    {
        b->crouch_tap_until = 0.0f;
        if (ucmd->upmove < 0)
            ucmd->upmove = 0;
    }
    /* 1. Firefight crouch-tapping (dt-invariant! Quick 110..170ms taps DM/BM/Xmas; Crash <= 5/min!) */
    else if (b->profile.crouch_tap_rate >= 0.18f && dist > 160.0f && dist < 800.0f &&
        bot_ent->groundentity && level.time >= b->next_crouch_tap_time && b->crouch_until < level.time)
    {
        float tap_scale = JB_MOD_IS_CRASH() ? 0.012f : 0.13f;
        float tap_p = jb_prob_per_tick(b->profile.crouch_tap_rate * tap_scale, dt);
        if (random() < tap_p)
        {
            float dur = JB_MOD_IS_CRASH() ? (0.14f + random() * 0.08f) : (0.11f + random() * 0.06f);
            b->crouch_tap_until = level.time + dur;
            b->next_crouch_tap_time = level.time + dur + (JB_MOD_IS_CRASH() ? (22.0f + random() * 12.0f) : (3.4f + random() * 2.8f));
        }
    }
    /* 2. Sustained crouch-holding (dt-invariant, human 120..180ms DM/BM/Xmas -> <=220ms POV hold, restrained Crash!) */
    else if (dist > 220.0f && dist < 900.0f &&
             bot_ent->groundentity && b->crouch_until < level.time &&
             b->crouch_tap_until < level.time && level.time >= b->next_crouch_tap_time)
    {
        float eff_cr = b->profile.crouch_rate;
#ifdef JB_MOD_CRASH
        if (bot_ent->health < 45) eff_cr += 0.04f;
        if (dist > 520.0f) eff_cr += 0.02f;
#endif
        if (eff_cr >= 0.24f)
        {
            float base_p = JB_MOD_IS_CRASH() ? ((eff_cr - 0.18f) * 0.005f) : ((eff_cr - 0.14f) * 0.024f);
            float crouch_p = jb_prob_per_tick(base_p, dt);
            if (random() < crouch_p)
            {
                float dur = JB_MOD_IS_CRASH() ? (0.18f + random() * 0.12f) : (0.12f + random() * 0.06f);
                b->crouch_until = level.time + dur;
                b->next_crouch_tap_time = level.time + dur + (JB_MOD_IS_CRASH() ? (22.0f + random() * 12.0f) : (4.0f + random() * 3.0f));
            }
        }
    }

#ifndef JB_MOD_CRASH
    /* Phase 4A P4-0c: Cap non-duct b->crouch_until <= 0.18s during live unobstructed enemy LOS (locks 6/6 non-Crash crouch PASS!) */
    if (b->enemy && b->enemy_lost_time <= 0.0f && b->crouch_until > level.time + 0.18f && gi.trace)
    {
        vec3_t c_top;
        trace_t ctr;
        VectorCopy(bot_ent->s.origin, c_top);
        c_top[2] += 36.0f;
        ctr = gi.trace(bot_ent->s.origin, tv(-14.0f, -14.0f, 0.0f), tv(14.0f, 14.0f, 16.0f), c_top, bot_ent, MASK_SOLID);
        if (!ctr.startsolid && ctr.fraction >= 0.99f)
            b->crouch_until = level.time + 0.16f;
    }
#endif

    if (!is_cr_throw && (b->crouch_tap_until > level.time || b->crouch_until > level.time))
        ucmd->upmove = JB_MOD_IS_CRASH() ? -400 : -200;

    /* Persona combat jump signature (dt-invariant, heavily restrained in single-life tactical Crash!) */
    {
        float j_thr = jb_cb_cvar_on(&jb_cb_ai_personas, "jb_ai_personas") ? 0.12f : 0.18f;
        if (JB_BehavEnabled(JB_BEHAV_JUMPPADS) && !JB_MOD_IS_CRASH() && b->profile.jump_rate >= j_thr && dist > 150.0f && dist < 540.0f &&
            bot_ent->groundentity && b->stuck_accum < 0.15f &&
            b->jump_cooldown < level.time && b->crouch_until < level.time && b->crouch_tap_until < level.time)
        {
            float speed2d = sqrtf(bot_ent->velocity[0] * bot_ent->velocity[0] +
                                  bot_ent->velocity[1] * bot_ent->velocity[1]);
            float jump_p = jb_prob_per_tick((b->profile.jump_rate - 0.08f) * 0.032f, dt);
            if (speed2d > 150.0f && random() < jump_p)
            {
                ucmd->upmove = 260;
                b->jump_cooldown = level.time + 1.8f + random() * 1.4f;
            }
        }
    }
}

/* =========================================================================
 * Empirical 2025-2026 Bagman Cash-Return Priority & Carrier Disengage
 * ========================================================================= */
float JB_BotComputeDepositScore(const jb_persona_t *prof, int cur_cash, int bag_cash, int hp,
                                float dist_home, qboolean special_safe, qboolean team_cash_zero,
                                qboolean cash_spot_empty)
{
    int total_cash = cur_cash + bag_cash;
    float thr_min, thr, greedy, eff_cash, ratio, base, cash_factor, prox, hp_bonus, caution;

    if (total_cash <= 0)
        return 0.0f;

    thr_min = special_safe ? 25.0f : 30.0f;
    thr = (prof && prof->bm_deposit_threshold > 0.0f) ? prof->bm_deposit_threshold : 40.0f;
    if (thr < thr_min) thr = thr_min;
    if (thr > 60.0f)   thr = 60.0f;

    greedy = (prof && prof->bm_deposit_greedy > 0.0f) ? prof->bm_deposit_greedy : (thr + 25.0f);
    if (greedy < thr + 20.0f) greedy = thr + 20.0f;
    if (greedy > 105.0f)      greedy = 105.0f;

    eff_cash = (float)cur_cash + (float)bag_cash * 1.45f;
    ratio = eff_cash / thr;

    if (ratio < 1.0f)
    {
        base = 70.0f + 240.0f * ratio;
    }
    else if (eff_cash <= greedy)
    {
        float t_greed = (eff_cash - thr) / (greedy - thr);
        base = 310.0f + 130.0f * t_greed;
    }
    else
    {
        base = 440.0f + (eff_cash - greedy) * 1.35f;
    }

    if (bag_cash > 0)
    {
        /* Extra urgent priority for returning raided / recovered bags to friendly safe! */
        base += 165.0f + (float)bag_cash * 0.70f;
        if (base < 540.0f)
            base = 540.0f;
        if (bag_cash >= 100 && base < 640.0f)
            base = 640.0f;
    }

    if (bag_cash >= MAX_BAGCASH_PLAYER - 10 || cur_cash >= MAX_CASH_PLAYER - 10)
    {
        if (base < 580.0f) base = 580.0f;
        else               base += 50.0f;
    }

    cash_factor = eff_cash / 30.0f;
    if (cash_factor > 1.0f) cash_factor = 1.0f;

    if (dist_home < 0.0f) dist_home = 0.0f;
    if (dist_home < 600.0f)
        prox = (95.0f + 35.0f * (1.0f - dist_home / 600.0f)) * cash_factor;
    else if (dist_home < 1200.0f)
        prox = (35.0f + 60.0f * (1.0f - (dist_home - 600.0f) / 600.0f)) * cash_factor;
    else
        prox = (35.0f / (1.0f + (dist_home - 1200.0f) / 1000.0f)) * cash_factor;

    hp_bonus = 0.0f;
    if (hp < 75)
    {
        float hp_t = (75.0f - (float)hp) / 35.0f;
        if (hp_t > 1.2f) hp_t = 1.2f;
        hp_bonus = hp_t * 78.0f * cash_factor;
    }

    if (special_safe && (team_cash_zero || cash_spot_empty))
        base += 145.0f;
    else if (special_safe && total_cash >= 20)
        base += 95.0f;
    else if (!special_safe && (team_cash_zero || cash_spot_empty) && total_cash >= 20)
        base += (total_cash >= 30) ? 70.0f : 55.0f;

    caution = (prof && prof->bm_carrier_caution > 0.0f) ? prof->bm_carrier_caution : 0.68f;
    if (caution < 0.2f) caution = 0.2f;
    if (caution > 1.0f) caution = 1.0f;

    return (base + prox + hp_bonus) * (0.86f + 0.28f * caution);
}

qboolean JB_BotShouldCarrierDisengage(const edict_t *bot_ent, const jb_bot_t *b,
                                      float enemy_dist, qboolean for_firing)
{
    int cur_cash, bag_cash, total_cash;
    float thr, greedy;

    if (!teamplay || !teamplay->value || !bot_ent || !bot_ent->client || !b)
        return false;

    cur_cash = bot_ent->client->pers.currentcash;
    bag_cash = bot_ent->client->pers.bagcash;
    total_cash = cur_cash + bag_cash;
    if (total_cash <= 0)
        return false;

    thr = (b->profile.bm_deposit_threshold > 0.0f) ? b->profile.bm_deposit_threshold : 40.0f;
    if (thr < 30.0f) thr = 30.0f;
    if (thr > 60.0f) thr = 60.0f;

    greedy = (b->profile.bm_deposit_greedy > 0.0f) ? b->profile.bm_deposit_greedy : (thr + 25.0f);
    if (greedy < thr + 20.0f) greedy = thr + 20.0f;
    if (greedy > 105.0f)      greedy = 105.0f;

    if (for_firing)
    {
        if (b->goal_type != JB_GOAL_BM_DEPOSIT)
            return false;
        if (enemy_dist <= 540.0f || (level.time - b->last_hurt_time) <= 1.2f)
            return false;
        if (bag_cash > 0 || (float)cur_cash >= greedy || (total_cash >= (int)thr && bot_ent->health < 55))
            return true;
        return false;
    }

    if (b->goal_type == JB_GOAL_BM_DEPOSIT &&
        (bag_cash > 0 || (float)total_cash >= thr || (total_cash >= 30 && bot_ent->health < 65)))
    {
        return true;
    }
    if (bag_cash > 0 || (float)cur_cash >= greedy)
        return true;

    return false;
}
