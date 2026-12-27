/*
 * jb_nav.h -- Phase 3 Navigation & Tactical Spatial Helper APIs.
 *
 * Separate header so callers (jb_combat.c, jb_brain.c, jb_crash.c, jb_main.c)
 * can consume Phase 3 nav foundations without modifying jb_bot.h or game ABI.
 */

#ifndef JB_NAV_H
#define JB_NAV_H

#include "jb_bot.h"

/* =========================================================================
 * Phase 3A/3B Navigation Foundations
 * ========================================================================= */

/* Fair BSP lightmap darkness sight-range multiplier in [0.45f, 1.0f].
 * Strictly gated by jb_ai_heatmap (returns 1.0f when jb_ai_heatmap == 0).
 * Always returns 1.0f when dist < 160u, ambient luminance >= 55, or target is
 * self-lit (EF_QUAD|EF_PENT|EF_COLOR_SHELL|EF_ROCKET|EF_BLASTER|EF_FLAMETHROWER,
 * RF2_FLAMETHROWER, onfiretime > 0, or client->weaponstate == WEAPON_FIRING). */
float JB_NavComputeDarknessRangeMult(const edict_t *target, float dist);

/* O(1) runtime (0 runtime traces after one-time per-anchor pre-cache of <= 16
 * octant-diverse LOS-clear overwatch nodes, max 8 anchors/map).
 * When has_ally != 0, prefers a cached 180-520u overwatch node forming a
 * 50-130 deg crossfire angle with ally_pos around anchor, clear of fire/hurt.
 * Returns selected node index (writing node origin to out_pos if non-NULL), or -1. */
int JB_NavPickCrossfireNode(const vec3_t anchor, const vec3_t ally_pos, int has_ally, vec3_t out_pos);

/* Fair acoustic doorway/corner approach portal (strictly <= 2 MASK_OPAQUE traces,
 * 0 heap allocations, ZERO through-wall tracking).
 * Finds a verified-visible graph node within 450u along a cheap bounded path (or
 * visible 1-hop neighbor) toward sound_pos so bots gaze at the visible corner or
 * doorway an enemy would emerge from — NEVER returns an occluded point behind a wall.
 * Writes the visible node origin (same Z frame as jb_nav.nodes[].origin) to out_portal_pos. */
qboolean JB_NavFindApproachPortal(const vec3_t bot_pos, const vec3_t sound_pos, vec3_t out_portal_pos);

/* Lightweight per-team decaying lane-congestion counter (0..4) for jb_ai_squad.
 * Adds a <= 1.25x soft A* cost bias when jb_ai_squad != 0 so teammates naturally
 * split parallel lanes instead of conga-lining down a single corridor. */
void JB_NavMarkTeamNodeTraffic(int team, int node_idx);
int  JB_NavGetTeamNodeTraffic(int team, int node_idx);

/* 0-1 trace safety check for jb_ai_micro combat cover peeks & retreat steps:
 * rejects Molotov ground fire (72u), active/imminent trigger_hurt & moving trains,
 * lethal drop-offs (JB_NavPointDropHazardous), and dry-into-water missteps. */
qboolean JB_NavIsSafeCoverStep(edict_t *ent, const vec3_t cand_pos);

/* Resets stuck, box-trap, macro-loop, hover-stall & path-progress timers cleanly
 * during safe out-of-LOS intentional jb_ai_micro stillness pauses so human pauses
 * never inflate stuck%. */
void JB_NavResetStuckForIntentionalPause(jb_bot_t *b, edict_t *ent);

#endif /* JB_NAV_H */
