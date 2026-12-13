"""Allocation patterns as grants and as the plans of a replay (implementation index I-14, selector causal_encoders).

A lean pass of Sprint 6.4. An allocation pattern (ocudu_cuda_isac.evaluation.context_matrix) says
for every opportunity of an episode which block range it is given, or that it is given none.
This module turns a pattern into what the accepted tools replay:

  grants   the grant of a block range: the base grant of the entries with another allocation and
           a transport block of its own size, and from it the grant of every slot of the frame,
           as Sprint 2.2 forms the grant of a slot. The range full is the grant of the entries
  stores   the store entry of each such grant, with the transmit grid that the fixture adapter of
           Sprint 2.1 writes for it. The adapter is a callable here, so that this module launches
           nothing
  plan     the channel plan of Sprint 2.3 for some entries under a pattern: every granted
           opportunity names the grant of its range and its slot, and an opportunity without a
           grant is not in the plan, so that no grid is formed and no record is written for it.
           The plans of the receiver follow from it as in Sprint 3.5
  place    where the record of an opportunity must lie under a pattern: at the offset of its
           block range, with the count of its subcarriers

Evaluator side: this module reads the manifest of an entry. It imports no array library.
"""

import json
from pathlib import Path

from ..evaluation import context_matrix as cm
from ..sensing import pilot_ls as reference
from . import cusense_frontend
from . import episode as episodes
from . import grant as grants
from . import grid_apply as replay
from . import native_estimate as ne
from . import replay_pusch as rp
from . import schedule as schedules

GRANTS_SCHEMA = "allocation-grants/v1"
CHANNEL_PLAN, REPLAY_PLAN, PLAN = cusense_frontend.CHANNEL_PLAN, cusense_frontend.REPLAY_PLAN, cusense_frontend.PLAN
STORE_DIR, REQUEST_DIR, NATIVE_DIR = "store", "request", "native"


class AllocationError(ValueError):
    """A pattern cannot be turned into grants or into a plan. The message says why."""


# ---------------------------------------------------------------- grants
def range_grant(base, name, item):
    """The grant of one block range: the base grant with that allocation and a transport block of its size.

    item is {"first_block", "blocks"} in blocks of the bandwidth part. The range full must be
    the allocation of the base grant, which is returned as it is: the entries of a set already
    carry it. Another range is the grant "<base>.<range>", whose block is generated from that
    name, so that the same range gives the same bytes on every host.
    """
    if not isinstance(base, grants.Grant):
        raise AllocationError("the grant of a range is built on a validated grant")
    if base.bwp_start_rb != 0:
        raise AllocationError("the ranges of a pattern are stated in blocks of the carrier, and the bandwidth part of "
                              "this grant does not start at block 0")
    if name == cm.SET_RANGE:
        if (base.prb_start, base.prb_count) != (item["first_block"], item["blocks"]):
            raise AllocationError(f"the range {name} is blocks {item['first_block']} to "
                                  f"{item['first_block'] + item['blocks'] - 1}, and the grant of the entries holds "
                                  f"{base.prb_start} to {base.prb_start + base.prb_count - 1}")
        return base
    record = base.record()
    record["grant_id"] = f"{base.grant_id}.{name}"
    record["allocation"] = dict(record["allocation"], prb_start=item["first_block"], prb_count=item["blocks"])
    try:
        bits = grants.transport_block_size(item["blocks"], base.symbol_count,
                                           6 * base.dmrs["cdm_groups_without_data"] * len(base.dmrs["symbols"]),
                                           base.bits_per_symbol, base.rate_x1024, base.layers)
        record["tb"] = {"generator": grants.TB_GENERATOR, "seed": record["grant_id"], "bytes": bits // 8}
        return grants.build(record)
    except grants.GrantError as error:
        raise AllocationError(f"the range {name} gives no legal grant: {error}") from None


def slot_grants(base, ranges, slots):
    """The grant of every range in every slot of the frame that the entries schedule: {(range, slot): grant}."""
    made = {}
    for name, item in ranges.items():
        first = range_grant(base, name, item)
        for slot in slots:
            try:
                made[(name, slot)] = schedules.slot_grant(first, slot)
            except schedules.ScheduleError as error:
                raise AllocationError(f"the range {name} gives no grant in slot {slot}: {error}") from None
    return made


def grant_facts(grant, name, slot):
    """What a record says of one grant of a range: its record, its place and the size of its block."""
    return {"grant_id": grant.grant_id, "range": name, "slot": slot,
            "record_sha256": schedules.record_sha256(grant.record()), "first_block": grant.prb_start,
            "blocks": grant.prb_count, "first_subcarrier": grant.subcarrier_start, "subcarriers": grant.subcarrier_count,
            "pilots_per_dmrs_symbol": len(grant.pilot_index) // len(grant.dmrs["symbols"]), "tbs_bits": grant.tbs_bits,
            "code_blocks": grant.derived().get("codeblocks")}


def realize_stores(base, ranges, slots, directory, adapter, say=None):
    """The store entry of every grant of a range other than full, with the transmit grid of the adapter.

    adapter(grant, request, native) runs the fixture adapter on the request of one grant and
    returns (values, provenance, facts): the transmit grid as a flat sequence
    X[tx_port, symbol, subcarrier], what a store entry records of where it came from, and what
    is kept of the check that the adapter made. A store entry that is whole is opened and not
    made again. Returns {grant_id: facts with "store" and "x_sha256"}.
    """
    directory, made = Path(directory), {}
    for (name, slot), grant in sorted(slot_grants(base, ranges, slots).items()):
        if name == cm.SET_RANGE:
            continue
        where = directory / grant.grant_id
        store_dir = where / STORE_DIR
        facts = grant_facts(grant, name, slot)
        try:
            if not (store_dir / "manifest.json").is_file():
                for stale in (where / REQUEST_DIR, where / NATIVE_DIR):
                    if stale.exists():
                        number = 1
                        while stale.with_name(f"{stale.name}.interrupted-{number}").exists():
                            number += 1
                        stale.rename(stale.with_name(f"{stale.name}.interrupted-{number}"))
                grants.export(grant, where / REQUEST_DIR)
                values, provenance, checked = adapter(grant, where / REQUEST_DIR, where / NATIVE_DIR)
                found = grants.check_reference(grant, values)
                grants.export(grant, store_dir, {"x": {"values": values, "provenance": provenance}})
                (where / "adapter.json").write_text(json.dumps({"pilots": found, "adapter": checked}, indent=2,
                                                               sort_keys=True) + "\n", encoding="ascii")
                if say is not None:
                    say(f"{grant.grant_id}: blocks {grant.prb_start} to {grant.prb_start + grant.prb_count - 1}, "
                        f"{grant.tbs_bits} bits, {found['occupied_re']} occupied elements")
            store = grants.open_store(store_dir)
        except grants.GrantError as error:
            raise AllocationError(f"the grant {grant.grant_id} has no usable store entry: {error}") from None
        if store.grant.record() != grant.record() or store.x is None:
            raise AllocationError(f"the store entry of {grant.grant_id} holds another record than its range gives, or no "
                                  "transmit grid")
        made[grant.grant_id] = dict(facts, store=str(store_dir.resolve()),
                                    x_sha256=store.manifest["files"]["x.npy"]["sha256"])
    return made


def grants_record(cell, base, ranges, slots, stores):
    """The allocation-grants/v1 record of one cell: every grant of a range, with its place and the hash of its grid."""
    full = {slot: grant_facts(grant, name, slot) for (name, slot), grant in slot_grants(base, ranges, slots).items()
            if name == cm.SET_RANGE}
    return {"schema": GRANTS_SCHEMA, "cell": cell, "base_grant": base.grant_id,
            "base_record_sha256": schedules.record_sha256(base.record()), "slots": list(slots),
            "ranges": {name: cm.placement(item) for name, item in ranges.items()},
            "set_grants": [full[slot] for slot in sorted(full)],
            "grants": [stores[name] for name in sorted(stores)]}


def by_place(record):
    """The grant of every range and slot of a grants record other than those of the set: {(range, slot): facts}."""
    return {(item["range"], item["slot"]): item for item in record["grants"]}


# ---------------------------------------------------------------- the plan of a replay
def given(pattern, opportunities):
    """The range of every opportunity of an entry under a pattern: a name or None, for an entry of that many.

    An entry of a research set holds the opportunities of the pattern record. Another entry,
    such as the reference pair of I-02, holds a whole number of bursts, and the rule of the
    pattern is realized for it: a draw depends on the pattern and the index alone.
    """
    slots = pattern["burst_slots"]
    if opportunities == len(pattern["opportunities"]):
        return [item["range"] for item in pattern["opportunities"]]
    if opportunities < 1 or opportunities % slots:
        raise AllocationError(f"an entry of {opportunities} opportunities holds no whole number of bursts of {slots} "
                              f"slots: the pattern {pattern['pattern']} is stated per burst")
    return cm.realize(pattern["pattern"], pattern["rule"], opportunities // slots, slots)


def pattern_plan(run_id, entries, pattern, cell, placed, bindings=None):
    """The channel plan of some entries under an allocation pattern.

    It starts from the plan of Sprint 2.3, which verifies every entry and the transmit grid of
    each of its grants. Then every opportunity takes the grant of its range in its slot, from
    the verified store entry that placed names for it, and an opportunity without a grant
    leaves the plan. placed is by_place() of the grants record of the cell. Returns the plan.
    """
    try:
        fixed = replay.entry_plan(run_id, entries, bindings=bindings)
    except replay.GridApplyError as error:
        raise AllocationError(f"the entries cannot be replayed: {error}") from None
    counts = {}
    for opportunity in fixed["opportunities"]:
        counts[opportunity["realization_id"]] = counts.get(opportunity["realization_id"], 0) + 1
    ranges = {name: given(pattern, count) for name, count in counts.items()}
    set_grants = {grant["grant_id"]: grant for grant in fixed["grants"]}
    bound, kept = {}, []
    for opportunity in fixed["opportunities"]:
        name = ranges[opportunity["realization_id"]][opportunity["index"]]
        if name is None:
            continue
        if name == cm.SET_RANGE:
            bound[opportunity["grant_id"]] = set_grants[opportunity["grant_id"]]
        else:
            facts = placed.get((name, opportunity["slot"]))
            if facts is None:
                raise AllocationError(f"the cell {cell} holds no grant of the range {name} in slot {opportunity['slot']}: "
                                      "the stage grants of the job realizes one for every range and slot")
            if facts["grant_id"] not in bound:
                try:
                    item = replay.grant_from_store(grants.open_store(facts["store"]))
                except (grants.GrantError, replay.GridApplyError) as error:
                    raise AllocationError(f"the store entry of {facts['grant_id']} is unusable: {error}") from None
                if item["x"]["sha256"] != facts["x_sha256"] or item["record_sha256"] != facts["record_sha256"]:
                    raise AllocationError(f"the store entry of {facts['grant_id']} differs from the hashes that the "
                                          "grants record binds")
                bound[facts["grant_id"]] = item
            opportunity = dict(opportunity, grant_id=facts["grant_id"])
        kept.append(opportunity)
    if not kept:
        raise AllocationError(f"the pattern {pattern['pattern']} grants no opportunity of these entries")
    fixed["grants"] = [bound[name] for name in sorted(bound)]
    fixed["opportunities"] = kept
    try:
        return replay.check_plan(fixed)
    except replay.GridApplyError as error:
        raise AllocationError(f"the plan under the pattern {pattern['pattern']} is refused: {error}") from None


def write_plans(run_id, entries, pattern, cell, placed, directory, rings, estimate, bindings=None, epoch=1,
                source="pusch_dmrs"):
    """The three plans of one tapped receiver replay of some entries under a pattern, written into directory.

    Returns (channel plan, plan of the tapped run). The plans of the receiver are built from
    the channel plan as Sprint 3.5 builds them: the stage O2 on one ring and the receiver's own
    estimate, the stage O3, on another, in the evidence mode timed.
    """
    directory = Path(directory)
    channel = pattern_plan(run_id, entries, pattern, cell, placed, bindings)
    try:
        replay.write_plan(channel, directory / CHANNEL_PLAN)
        rp.write_plan(rp.build_plan(run_id, directory / CHANNEL_PLAN), directory / REPLAY_PLAN)
        wanted = ne.estimate_spec(estimate["copy_stream"], estimate["landing"], estimate["timeout_us"],
                                  cusense_frontend.ring_of(rings["o3"]), source)
        plan = ne.build_plan(run_id, directory / REPLAY_PLAN, "timed", cusense_frontend.ring_of(rings["o2"]), wanted,
                             epoch=epoch, source=source)
        ne.write_plan(plan, directory / PLAN)
    except (replay.GridApplyError, rp.ReplayPuschError, ne.NativeEstimatePlanError,
            cusense_frontend.CuSenseFrontendError, KeyError, TypeError, ValueError) as error:
        raise AllocationError(f"the entries cannot be replayed under the pattern {pattern['pattern']}: {error}") from None
    return channel, plan


# ---------------------------------------------------------------- where a record lies
def opportunities_of(channel):
    """What every opportunity of a channel plan is, by the keys that its record carries.

    Returns {(episode key, opportunity key): {"entry", "case", "index", "grant_id", "slot"}}
    with the keys as the integers of a record header.
    """
    names = {name: case for case, name in episodes.FILES.items() if case in episodes.CASES}
    try:
        owner = {source["realization_id"]: (str(Path(source["h"]["path"]).parent), names[Path(source["h"]["path"]).name])
                 for source in channel["sources"]}
        made = {}
        for item in channel["opportunities"]:
            directory, case = owner[item["realization_id"]]
            key = (int(reference.opaque_key(item["realization_id"]), 16), int(reference.opaque_key(item["opportunity_id"]), 16))
            made[key] = {"entry": directory, "case": case, "index": item["index"], "grant_id": item["grant_id"],
                         "slot": item["slot"]}
    except (KeyError, TypeError, ValueError) as error:
        raise AllocationError(f"the channel plan does not name what its records were formed from: {error!r}") from None
    return made


def placement_problems(records, channel, pattern, cell):
    """Every record of a replay against the pattern: does it lie at the offset of its block range? Returns (facts, problems).

    A record must belong to a granted opportunity of the plan, start at the first subcarrier of
    the range that the pattern gives its opportunity and hold the subcarriers of that range. A
    granted opportunity without a record and a record of an opportunity without a grant are
    problems, each named.
    """
    where = opportunities_of(channel)
    counts = {}
    for item in where.values():
        counts[(item["entry"], item["case"])] = max(counts.get((item["entry"], item["case"]), 0), item["index"] + 1)
    problems, seen, by_range = [], set(), {}
    for record in records:
        header = record.header
        found = where.get((header["episode"], header["opportunity"]))
        if found is None:
            problems.append(f"the record {header['sequence']} names an opportunity that the pattern does not grant")
            continue
        seen.add((header["episode"], header["opportunity"]))
        try:
            total = counts[(found["entry"], found["case"])]
            total += -total % pattern["burst_slots"]
            name = given(pattern, total)[found["index"]]
            wanted = cm.placement(pattern["ranges"][cell][name])
        except (AllocationError, KeyError, IndexError, TypeError) as error:
            problems.append(f"the record {header['sequence']} has no place under the pattern: {error!r}")
            continue
        by_range[name] = by_range.get(name, 0) + 1
        if (header["first_subcarrier"], header["subcarrier_count"]) != (wanted["first_subcarrier"], wanted["subcarriers"]):
            problems.append(f"the record {header['sequence']} of the range {name} lies at subcarrier "
                            f"{header['first_subcarrier']} with {header['subcarrier_count']} subcarriers, and its range "
                            f"holds {wanted['subcarriers']} from subcarrier {wanted['first_subcarrier']}")
    missing = len(where) - len(seen)
    if missing:
        problems.append(f"{missing} granted opportunities have no record")
    return {"records": len(records), "granted": len(where), "at_offset": len(records) - sum(
        "lies at subcarrier" in problem or "names an opportunity" in problem or "has no place" in problem
        for problem in problems), "by_range": dict(sorted(by_range.items()))}, problems
