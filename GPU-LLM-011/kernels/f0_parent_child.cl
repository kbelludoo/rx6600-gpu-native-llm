// OpenCL C 2.0 Kernels para teste de Device-Side Enqueue
// Alvo: AMD Radeon RX 6600 (gfx1032, driver 3652.0)
// Compilado obrigatoriamente com: -cl-std=CL2.0

// Kernel Filho: incrementa o valor de uma posicao no buffer e registra o ID da execucao
kernel void child_worker(global int* buffer, int child_id, int multiplier) {
    int gid = get_global_id(0);
    atomic_add(&buffer[child_id], (gid + 1) * multiplier);
}

// Kernel Pai 1: despacha 1 filho
kernel void parent_single_child(global int* status_buffer, global int* output_buffer) {
    // Apenas a thread 0 despacha o filho
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(16, 16);
        
        int err = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
            ^{ child_worker(output_buffer, 0, 1); });
            
        status_buffer[0] = err;
    }
}

// Kernel Pai 2: despacha 2 filhos com dependencia de evento explicita
kernel void parent_two_children_event(global int* status_buffer, global int* output_buffer) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(16, 16);
        clk_event_t evt1;
        
        // Despacha filho 1 gerando evt1
        int err1 = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r,
            0, NULL, &evt1,
            ^{ child_worker(output_buffer, 0, 10); });
            
        status_buffer[0] = err1;
        
        if (err1 == CLK_SUCCESS) {
            // Despacha filho 2 esperando evt1
            int err2 = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_NO_WAIT, r,
                1, &evt1, NULL,
                ^{ child_worker(output_buffer, 1, 20); });
            status_buffer[1] = err2;
            release_event(evt1);
        } else {
            status_buffer[1] = -999;
        }
    }
}

// Kernel Pai N: despacha N filhos em cadeia
kernel void parent_chain_children(global int* status_buffer, global int* output_buffer, int num_children) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(16, 16);
        
        for (int i = 0; i < num_children; i++) {
            int child_idx = i;
            int err = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ child_worker(output_buffer, child_idx, child_idx + 1); });
            status_buffer[i] = err;
        }
    }
}
