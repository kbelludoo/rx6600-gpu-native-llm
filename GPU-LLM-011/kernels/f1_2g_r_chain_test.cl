// OpenCL C 2.0 Kernels para GPU-LLM-011: Subgates R0 e R1 (Hardening de Eventos On-Device)
// Driver Alvo: AMD Radeon RX 6600 (OpenCL C 2.0)

typedef struct {
    int dispatches_attempted;
    int dispatches_enqueued;
    int dispatches_completed;
    int dispatches_failed;
    int last_error_code;
    int failed_stage;
} EventChainCounters;

// Kernel simples que registra ordem de execução
kernel void op_marker_node(global int* order_markers, global int* completion_counter, int node_id) {
    if (get_global_id(0) == 0) {
        int idx = atomic_inc(completion_counter);
        order_markers[idx] = node_id;
    }
}

// Subgate R0: Encadeamento de 3 operadores com clk_event_t explícito
kernel void parent_chain_r0(
    global EventChainCounters* counters,
    global int* order_markers,
    global int* completion_counter
) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r1 = ndrange_1D(1, 1);

        clk_event_t evt0;
        clk_event_t evt1;
        clk_event_t evt2;

        // Op 0: sem dependências
        counters->dispatches_attempted++;
        int rc0 = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r1, 0, NULL, &evt0,
            ^{ op_marker_node(order_markers, completion_counter, 100); });
        if (rc0 != CLK_SUCCESS) {
            counters->dispatches_failed++;
            counters->last_error_code = rc0;
            counters->failed_stage = 0;
            return;
        }
        counters->dispatches_enqueued++;

        // Op 1: depende de evt0
        counters->dispatches_attempted++;
        clk_event_t wait0[1] = { evt0 };
        int rc1 = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r1, 1, wait0, &evt1,
            ^{ op_marker_node(order_markers, completion_counter, 101); });
        release_event(evt0);
        if (rc1 != CLK_SUCCESS) {
            counters->dispatches_failed++;
            counters->last_error_code = rc1;
            counters->failed_stage = 1;
            return;
        }
        counters->dispatches_enqueued++;

        // Op 2: depende de evt1
        counters->dispatches_attempted++;
        clk_event_t wait1[1] = { evt1 };
        int rc2 = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r1, 1, wait1, &evt2,
            ^{ op_marker_node(order_markers, completion_counter, 102); });
        release_event(evt1);
        if (rc2 != CLK_SUCCESS) {
            counters->dispatches_failed++;
            counters->last_error_code = rc2;
            counters->failed_stage = 2;
            return;
        }
        counters->dispatches_enqueued++;

        release_event(evt2);
    }
}

// Subgate R1: Encadeamento de 16 operadores com clk_event_t explícito
kernel void parent_chain_r1(
    global EventChainCounters* counters,
    global int* order_markers,
    global int* completion_counter
) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r1 = ndrange_1D(1, 1);

        clk_event_t prev_evt;
        bool has_prev = false;

        for (int i = 0; i < 16; i++) {
            counters->dispatches_attempted++;
            clk_event_t next_evt;
            int rc = 0;

            if (!has_prev) {
                rc = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r1, 0, NULL, &next_evt,
                    ^{ op_marker_node(order_markers, completion_counter, 200 + i); });
            } else {
                clk_event_t wait_list[1] = { prev_evt };
                rc = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r1, 1, wait_list, &next_evt,
                    ^{ op_marker_node(order_markers, completion_counter, 200 + i); });
                release_event(prev_evt);
            }

            if (rc != CLK_SUCCESS) {
                counters->dispatches_failed++;
                counters->last_error_code = rc;
                counters->failed_stage = i;
                return;
            }

            counters->dispatches_enqueued++;
            prev_evt = next_evt;
            has_prev = true;
        }

        if (has_prev) {
            release_event(prev_evt);
        }
    }
}
