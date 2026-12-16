# Architecture deep dive

Diagrams below render natively on GitHub (Mermaid). They map 1:1 onto the source;
each note points at the file that implements the step.

## Contents

- [Context + service lifecycle](#context--service-lifecycle)
- [Kernel-dispatch timing (`kernel-trace`)](#kernel-dispatch-timing-kernel-trace)
- [Counter collection (`counter-collection`)](#counter-collection-counter-collection)
- [Kernel replay (`kernel-replay`)](#kernel-replay-kernel-replay)
- [Buffer delivery model](#buffer-delivery-model)

---

## Context + service lifecycle

A tool owns one **context**. It attaches services while the context is stopped,
starts it before the app runs, and the engine finalizes it at exit.

```mermaid
stateDiagram-v2
    [*] --> Created: rocprofiler_create_context
    Created --> Configured: attach services (buffers, dispatch counting, callbacks)
    Configured --> Started: rocprofiler_start_context
    Started --> Intercepting: app creates queues → intercept queue installed
    Intercepting --> Finalized: atexit → finalize() flushes buffers + closes CSV
    Finalized --> [*]
```

Source: `source/lib/tool.cpp` (`tool_init`/`tool_fini`), per-mode
`setup_*`/`finalize_*` in `source/lib/*.cpp`, and the engine's atexit in
`source/lib/engine/registration.cpp` (`engine_finalize`).

---

## Kernel-dispatch timing (`kernel-trace`)

The engine turns the app's queue into an **intercept queue**, then rewrites each
kernel packet so a proxy signal it owns fires on completion. A trailing
barrier-AND re-completes the app's original signal so the app still sees its
kernel finish.

```mermaid
sequenceDiagram
    autonumber
    participant APP as app (queue submit)
    participant PW as packet_writer (engine)
    participant GPU
    participant CB as on_dispatch_complete (engine)
    participant BUF as kernel buffer
    participant TCB as tool kernel_buffer_callback

    APP->>PW: kernel-dispatch AQL packet (app_signal)
    PW->>PW: redirect completion → prof_signal
    PW->>PW: append barrier-AND(dep=prof_signal, completes=app_signal)
    PW->>GPU: kernel(prof_signal), barrier
    GPU-->>CB: prof_signal == 0
    CB->>CB: hsa_amd_profiling_get_dispatch_time (start/end)
    CB->>BUF: emit KERNEL_DISPATCH record
    Note over BUF: delivered at watermark or finalize flush
    BUF->>TCB: deliver record(s)
    TCB->>TCB: resolve kernel name + write_csv_row
```

Source: `source/lib/engine/kernel_dispatch.cpp` (`packet_writer`,
`on_dispatch_complete`), tool side in `source/lib/kernel_trace.cpp`.

---

## Counter collection (`counter-collection`)

Same intercept queue, but instead of just timing, the engine asks the tool which
counters to collect for each dispatch, brackets the kernel with aqlprofile
**START / READ / STOP** packets, and reads the PMC values back when STOP retires.

```mermaid
sequenceDiagram
    autonumber
    participant APP as app (queue submit)
    participant PW as packet_writer (engine)
    participant TOOL as tool dispatch_config_callback
    participant GPU
    participant CB as on_counter_complete (engine)
    participant BUF as counter buffer
    participant TCB as tool counter_buffer_callback
    participant CSV as counter_collection.csv

    APP->>PW: kernel-dispatch AQL packet
    PW->>TOOL: which counter config for this dispatch?
    TOOL-->>PW: config id (e.g. SQ_WAVES)
    PW->>GPU: START, kernel, READ, STOP(+pmc_signal)
    GPU-->>CB: pmc_signal == 0 (PMCs latched)
    CB->>CB: pmc_session_read()
    CB->>BUF: emit DISPATCH_HEADER, then one VALUE per counter
    Note over BUF: header precedes its values in the same flush
    BUF->>TCB: deliver records
    TCB->>TCB: decode instance id → counter name
    TCB->>CSV: write_csv_row (one row per counter per dispatch)
```

> [!IMPORTANT]
> The header **must** precede its VALUE records: the tool keys per-dispatch
> metadata off the `DISPATCH_HEADER`, then attaches each following `VALUE` to it
> by `dispatch_id`.

Source: `source/lib/engine/kernel_dispatch.cpp` (counter hook in `packet_writer`,
`on_counter_complete`), `source/lib/engine/counter_pmc.cpp` (aqlprofile session),
tool side in `source/lib/counter_collection.cpp`.

---

## Kernel replay (`kernel-replay`)

A GPU can count only a few hardware events at a time. `counter-collection` asks
for one counter config per dispatch, so anything that does not fit in one run of
the kernel is lost. Kernel replay runs the **same dispatch** several times, one
counter config per pass, and puts device memory back between passes so every pass
sees the inputs the first one saw. The application observes one execution.

```mermaid
sequenceDiagram
    autonumber
    participant APP as app (queue submit)
    participant PW as packet_writer / replay_dispatch (engine)
    participant TOOL as tool (replay + config callbacks)
    participant MEM as kernel_replay.cpp (snapshot / restore)
    participant GPU
    participant BUF as counter buffer

    APP->>PW: one kernel-dispatch AQL packet (app_signal)
    PW->>TOOL: KERNEL_REPLAY CONFIG, phase enter
    TOOL-->>PW: replay_pass_count → N
    PW->>GPU: barrier(drain_signal)
    GPU-->>PW: drain_signal == 0 (earlier work finished)
    PW->>MEM: replay_snapshot() device → host
    loop pass k = 0 .. N-1
        PW->>TOOL: KERNEL_REPLAY PASS k, phase enter
        PW->>TOOL: which counter config for this dispatch?
        TOOL-->>PW: config for pass k
        PW->>GPU: START, kernel (no app signal), READ, STOP(+pass_signal)
        GPU-->>PW: pass_signal == 0 (waited on the submitting thread)
        PW->>BUF: DISPATCH_HEADER, then VALUE records for pass k
        PW->>TOOL: KERNEL_REPLAY PASS k, phase exit
        opt k < N-1
            PW->>MEM: replay_restore() host → device
        end
    end
    PW->>TOOL: KERNEL_REPLAY CONFIG, phase exit
    PW->>GPU: barrier(completes app_signal)
    GPU-->>APP: app_signal == 0, once
```

Four things make this correct, and each is one small piece of code:

| Requirement | How the engine meets it |
|-------------|-------------------------|
| Memory is stable when it is saved | A barrier packet with the BARRIER bit is submitted first and waited on, so every earlier packet on the queue has finished. |
| Every pass sees the same inputs | Device allocations are tracked from `hsa_amd_memory_pool_allocate` / `_free` and copied back with `hsa_memory_copy` before every pass after the first. |
| The app sees one completion | The kernel copies sent to the GPU carry no app signal; one trailing barrier completes the app's signal after the last pass. |
| Records can be told apart | All passes share one `dispatch_id`; the engine emits each pass's header and values in pass order, and the tool counts headers. |

There is no restore after the last pass: what that pass wrote is the result the
application asked for.

The lite engine now gates **all submissions and queue creation** while a replay
service is active. It declines replay if more than one queue has ever been
created; it does not claim the SDK's agent-wide drain or multi-stream support.
Nested GPU submissions from tool callbacks abort with a diagnostic. GPU waits
are bounded by a 60-second steady-clock deadline.

Snapshot blocks carry an allocation generation, not just an address and size.
Before any restore copy, the entire live inventory must match. Freeing and
reallocating at the same address with the same size therefore cannot overwrite a
new allocation, and a missing block is a failure rather than a silent skip.
Concurrent allocation/free during replay is still outside the supported scope.

These are intentionally small adaptations of the current upstream
[isolation contract](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/docs/conceptual/kernel_replay/kernel_replay_concurrency_and_isolation.md),
[snapshot contract](https://github.com/ROCm/rocm-systems/blob/develop/projects/rocprofiler-sdk/source/docs/conceptual/kernel_replay/kernel_replay_memory_snapshot.md),
and the callback-reentrancy issue in
[ROCm/rocm-systems#17725](https://github.com/ROCm/rocm-systems/pull/17725).
The upstream per-agent locks, snapshot backing-store options, device-symbol
discovery, and localized context masks are not ported into this teaching engine.
CONFIG exposes default options, but any nonzero backing-store flags decline
replay explicitly; host-vector storage is not advertised as pinned or device storage.

Recent HIP runtimes create queues through descriptor-based `hsa_amd_queue_create`.
Lite intercepts that entry point when the HSA headers/table expose it, and creates
compute InterceptQueues directly, without first creating and destroying a plain
queue. This applies the relevant fix from
[ROCm/rocm-systems#15991](https://github.com/ROCm/rocm-systems/pull/15991).
Batch partial success is retained, invalid descriptors fail per entry, and
non-compute descriptors go to the runtime unchanged. Device-memory ring requests
explicitly fall back to system memory; non-default priority and CU masks are
rejected rather than silently ignored.

> [!IMPORTANT]
> Unlike `counter-collection`, a replay pass is **synchronous**: the engine waits
> for the pass on the submitting thread and reads the counters there. It has to,
> because the next step (restore, then the next pass) must not start until this
> pass is completely done.

> [!NOTE]
> The pass count comes from the tool, per dispatch. Returning 1, or not setting
> `replay_pass_count` at all, means "run it once": the dispatch takes the normal
> path with no snapshot.

What is left out compared to the real SDK is listed at the top of
`replay_dispatch()` and in the README caveats.

Source: `source/lib/engine/kernel_dispatch.cpp` (`replay_dispatch`,
`run_replay_pass`, the replay hook in `packet_writer`),
`source/lib/engine/kernel_replay.cpp` (allocation tracking, `replay_snapshot`,
`replay_restore`), `source/lib/engine/context.cpp` (one subscriber per process),
tool side in `source/lib/kernel_replay.cpp`. Real SDK counterparts:
`source/lib/rocprofiler-sdk/hsa/queue.cpp` (the replay window) and
`source/lib/rocprofiler-sdk/kernel_replay/`. Public API:
`rocprofiler-sdk/experimental/kernel_replay.h`.

---

## Buffer delivery model

Records are appended to an in-memory buffer and delivered to the tool's callback
in batches — when the record count crosses the **watermark**, or on an explicit
**flush** at finalize.

```mermaid
flowchart TD
    emit["buffer_emit(record)"] --> chk{"records ≥ watermark<br/>or watermark == 0?"}
    chk -->|yes| flush["flush_locked → tool callback(headers[])"]
    chk -->|no| hold["hold in buffer"]
    hold -.->|"later"| emit
    fin["finalize: rocprofiler_flush_buffer"] --> flush
    flush --> tool["tool demuxes by category/kind → CSV"]
```

> [!WARNING]
> All modes here use a large watermark, so in practice a short run only delivers
> at the **finalize flush**. That is exactly why the engine's atexit-driven
> finalize (Step 8) is required — without it the CSV stays empty even though the
> records were emitted.

Source: `source/lib/engine/buffer.cpp` (`buffer_emit`, `flush_locked`),
`rocprofiler_flush_buffer`.
