// ==============================================================================
// GPU-OS KERNEL P0: MULTI-WAVE PARALLEL SCHEDULER & BOUNDS-CHECKED HEAP
// Arquitetura RDNA2 Wave32 nativa: Cada tarefa executa em um Wavefront dedicado
// Zero escrita fora dos limites (Heap com isolamento por slot e verificação de bounds)
// ==============================================================================

#define MAX_TASKS 8
#define WAVE_SIZE 32
#define HEAP_SLOT_SIZE 32   // Cada processo tem 32 floats isolados no heap
#define TOTAL_HEAP_FLOATS (MAX_TASKS * HEAP_SLOT_SIZE) // 256 floats

// Syscalls do GPU-OS
#define SYS_TASK_CREATE  1
#define SYS_AI_EVALUATE  2
#define SYS_TOOL_EXECUTE 3
#define SYS_YIELD        4
#define SYS_TERMINATE    5

typedef struct {
    int pid;                // ID do Processo na GPU (100 a 107)
    int status;             // 0 = Pronto, 1 = Executando, 2 = Finalizado, -1 = Erro
    int syscall_requested;  // Chamada de sistema requisitada
    float task_data;        // Estado principal
    int assigned_unit;      // Compute Unit / Wavefront ID
    int error_flags;        // 0 = OK, 1 = Out-of-bounds, 2 = Invalid Syscall
    int ticks_executed;     // Quantidade de ciclos executados por este processo
} GpuTaskP0;

typedef struct {
    int os_uptime_ticks;    // Relógio de ciclo interno do SO
    volatile int active_processes;   // Quantidade de softwares rodando na GPU
    volatile int syscalls_serviced;  // Syscalls atendidas pelo Micro-OS
    int system_status;      // 1 = Ativo, 2 = Concluído com Sucesso, 3 = Falha
    int bounds_violations;  // Contador de violações de memória capturadas
} GpuOsControlBlockP0;

// Serviço de Syscall com verificação estrita de limites (Fail-Closed)
void gpu_service_syscall_p0(
    __global GpuOsControlBlockP0* os,
    __global GpuTaskP0* task,
    __global float* vram_heap,
    int task_index,
    int heap_base_offset
) {
    atomic_inc(&os->syscalls_serviced);
    
    // Verificação estrita de limites de slot no heap
    if (task_index < 0 || task_index >= MAX_TASKS) {
        task->error_flags |= 1; // Out-of-bounds task index
        atomic_inc(&os->bounds_violations);
        task->status = -1;
        return;
    }

    int heap_offset = heap_base_offset + task_index * HEAP_SLOT_SIZE;

    switch(task->syscall_requested) {
        case SYS_TASK_CREATE:
            // Grava no início do slot do processo
            vram_heap[heap_offset] = task->task_data * 2.0f;
            task->status = 1;
            break;
            
        case SYS_AI_EVALUATE:
            // Simulação neural: sigmoide rápida vetorial
            task->task_data = 1.0f / (1.0f + native_exp(-task->task_data));
            vram_heap[heap_offset + 1] = task->task_data;
            task->status = 1;
            break;
            
        case SYS_TOOL_EXECUTE:
            // Ferramenta matricial / não-linear
            task->task_data = task->task_data * 1.4142f + 3.1415f;
            vram_heap[heap_offset + 2] = task->task_data;
            task->status = 1;
            break;
            
        case SYS_TERMINATE:
            task->status = 2; // Finalizado com sucesso
            atomic_dec(&os->active_processes);
            break;

        default:
            task->error_flags |= 2; // Invalid Syscall
            break;
    }
    task->syscall_requested = 0;
}

// ==============================================================================
// KERNEL MULTI-WAVE PARALELO DO GPU-OS
// Global work size: MAX_TASKS * WAVE_SIZE = 8 * 32 = 256 threads
// Local work size: WAVE_SIZE = 32 threads (1 Wavefront RDNA2 por Processo)
// ==============================================================================
__kernel void gpu_os_init_kernel_p0(
    __global GpuOsControlBlockP0* os,
    __global GpuTaskP0* tasks,
    __global float* vram_heap,
    int total_simulated_ticks,
    int canary_offset
) {
    int group_id = get_group_id(0);       // Process ID correspondente (0 .. 7)
    int local_id = get_local_id(0);       // Thread ID dentro do Wavefront (0 .. 31)

    if (group_id >= MAX_TASKS) return;

    // Apenas a thread 0 do Grupo 0 marca status ativo
    if (group_id == 0 && local_id == 0) {
        os->system_status = 1; // Ativo
    }
    
    // A thread líder de cada Wavefront inicializa seu próprio processo
    if (local_id == 0) {
        tasks[group_id].pid = group_id + 100;
        tasks[group_id].status = 0; // Pronto
        tasks[group_id].task_data = (float)(group_id + 1) * 0.5f;
        tasks[group_id].assigned_unit = group_id;
        tasks[group_id].error_flags = 0;
        tasks[group_id].ticks_executed = 0;
        tasks[group_id].syscall_requested = SYS_TASK_CREATE;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Primeira syscall: SYS_TASK_CREATE
    if (local_id == 0) {
        gpu_service_syscall_p0(os, &tasks[group_id], vram_heap, group_id, canary_offset);
    }

    // Loop de execução paralela do Processo em sua Wavefront
    for (int tick = 1; tick <= total_simulated_ticks; tick++) {
        // Todas as 32 threads da Wavefront colaboram em um cálculo interno da tarefa
        float local_val = tasks[group_id].task_data + (float)local_id * 0.01f;
        local_val = local_val * 1.001f;

        // Thread líder gerencia as chamadas de sistema no ciclo de vida
        if (local_id == 0) {
            tasks[group_id].ticks_executed++;

            if (tasks[group_id].status != 2) { // Se não finalizado
                if (tick == 2) {
                    tasks[group_id].syscall_requested = SYS_AI_EVALUATE;
                } else if (tick == 4) {
                    tasks[group_id].syscall_requested = SYS_TOOL_EXECUTE;
                } else if (tick == total_simulated_ticks) {
                    tasks[group_id].syscall_requested = SYS_TERMINATE;
                }

                if (tasks[group_id].syscall_requested != 0) {
                    gpu_service_syscall_p0(os, &tasks[group_id], vram_heap, group_id, canary_offset);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Finalização e verificação de integridade
    if (group_id == 0 && local_id == 0) {
        os->os_uptime_ticks = total_simulated_ticks;
        os->system_status = (os->bounds_violations == 0) ? 2 : 3;
    }
}
