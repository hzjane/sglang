"""Device-planned expert paging from XPU pinned host memory."""

import triton
import triton.language as tl


@triton.jit
def _decide(
    TopK,
    Weights,
    Step,
    SlotExpert,
    ExpertSlot,
    LastUse,
    Src,
    Dst,
    Count,
    RunIds,
    RunWeights,
    ReadyExpert,
    PrefetchHits,
    T: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    entry = tl.arange(0, BLOCK_T)
    slot = tl.arange(0, BLOCK_K)
    routed = tl.load(TopK + entry, entry < T, other=-1)
    valid = (routed >= 0) & (routed < E)
    resident = tl.load(ExpertSlot + routed, valid, other=-1)
    hit = resident >= 0
    keep = tl.sum((slot[:, None] == resident[None, :]).to(tl.int32), 1) > 0
    first = tl.min(
        tl.where(routed[:, None] == routed[None, :], entry[None, :], BLOCK_T),
        1,
    )
    miss = valid & ~hit & (entry == first)
    count = tl.sum(miss.to(tl.int32), 0)
    stamp = tl.load(Step) + 1
    mapped = resident

    if count > 0:
        # Sort unused slots by (last use, slot id). Assign one victim to each
        # distinct missing expert. T <= K guarantees enough victims.
        age = tl.load(LastUse + slot, slot < K, other=0)
        priority = age.to(tl.uint64) * BLOCK_K + slot.to(tl.uint64)
        priority = tl.where((slot < K) & ~keep, priority, 0xFFFFFFFFFFFFFFFF)
        victims = (tl.sort(priority, descending=False) % BLOCK_K).to(tl.int32)
        page = tl.cumsum(miss.to(tl.int32), 0) - 1
        new_slot = tl.gather(victims, tl.maximum(page, 0), axis=0)
        evicted = tl.load(SlotExpert + new_slot, miss, other=-1)
        # Old and new experts are disjoint because a miss was absent.
        tl.store(ExpertSlot + evicted, -1, miss & (evicted >= 0))
        tl.store(ExpertSlot + routed, new_slot, miss)
        tl.store(SlotExpert + new_slot, routed, miss)
        tl.store(LastUse + new_slot, stamp, miss)
        source = routed
        if PREFETCH:
            for staging_row in tl.static_range(PREFETCH):
                ready = tl.load(ReadyExpert + staging_row)
                source = tl.where(miss & (routed == ready), -1 - staging_row, source)
            if PrefetchHits is not None:
                hits = tl.sum((miss & (source < 0)).to(tl.int32), 0)
                tl.store(PrefetchHits, tl.load(PrefetchHits) + hits)
        tl.store(Src + page, source, miss)
        tl.store(Dst + page, new_slot, miss)
        missing_slot = tl.gather(new_slot, first, axis=0)
        mapped = tl.where(hit, resident, missing_slot)

    tl.store(LastUse + slot, stamp, (slot < K) & keep)
    tl.store(Step, stamp)
    tl.store(Count, count)
    weights = tl.load(Weights + entry, entry < T, other=0)
    active = valid & (mapped >= 0)
    tl.store(RunIds + entry, tl.where(active, mapped, 0), entry < T)
    tl.store(RunWeights + entry, tl.where(active, weights, 0), entry < T)


def paged_experts_decide(
    topk,
    weights,
    step,
    slot_expert,
    expert_slot,
    last_use,
    src,
    dst,
    count,
    ids,
    scores,
    *,
    ready_expert=None,
    prefetch_hits=None,
):
    entries, experts, slots = topk.numel(), expert_slot.numel(), slot_expert.numel()
    _decide[(1,)](
        topk,
        weights,
        step,
        slot_expert,
        expert_slot,
        last_use,
        src,
        dst,
        count,
        ids,
        scores,
        ready_expert,
        prefetch_hits,
        entries,
        experts,
        slots,
        triton.next_power_of_2(max(entries, 1)),
        triton.next_power_of_2(slots),
        ready_expert.numel() if ready_expert is not None else 0,
        num_warps=4,
    )


@triton.jit
def _gather(
    Hosts,
    Tables,
    Scratch,
    Src,
    Dst,
    Count,
    ROW_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    count = tl.load(Count)
    tile = tl.program_id(0) * BLOCK
    lane = tl.arange(0, BLOCK)
    offset = tile + lane
    stride = tl.num_programs(0) * BLOCK
    for field in tl.static_range(len(ROW_WORDS)):
        words = ROW_WORDS[field]
        total = count * words
        host = tl.load(Hosts + field).to(tl.pointer_type(tl.uint32))
        table = tl.load(Tables + field).to(tl.pointer_type(tl.uint32))
        if PREFETCH:
            cached = tl.load(Scratch + field).to(tl.pointer_type(tl.uint32))
        if words % BLOCK == 0:
            # A complete weight tile belongs to one expert. Select its source
            # once so both branches keep contiguous vector loads.
            for start in range(tile, total, stride):
                page = start // words
                word = start % words + lane
                expert = tl.load(Src + page).to(tl.int64)
                slot = tl.load(Dst + page).to(tl.int64)
                if PREFETCH:
                    if expert < 0:
                        value = tl.load(
                            cached + (-expert - 1) * words + word, cache_modifier=".cg"
                        )
                    else:
                        value = tl.load(host + expert * words + word)
                else:
                    value = tl.load(host + expert * words + word)
                tl.store(table + slot * words + word, value)
        else:
            for start in range(0, total, stride):
                position = start + offset
                page = position // words
                word = position % words
                active = position < total
                expert = tl.load(Src + page, active, other=0).to(tl.int64)
                slot = tl.load(Dst + page, active, other=0).to(tl.int64)
                if PREFETCH:
                    staged = expert < 0
                    host_value = tl.load(
                        host + expert * words + word, active & ~staged, other=0
                    )
                    cached_value = tl.load(
                        cached + (-expert - 1) * words + word,
                        active & staged,
                        other=0,
                        cache_modifier=".cg",
                    )
                    value = tl.where(staged, cached_value, host_value)
                else:
                    value = tl.load(host + expert * words + word, active, other=0)
                tl.store(table + slot * words + word, value, active)


def paged_experts_gather(
    hosts, tables, row_words, src, dst, count, blocks, *, scratch=None
):
    _gather[(blocks,)](
        hosts,
        tables,
        scratch,
        src,
        dst,
        count,
        row_words,
        BLOCK=512,
        PREFETCH=scratch is not None,
        num_warps=4,
    )
