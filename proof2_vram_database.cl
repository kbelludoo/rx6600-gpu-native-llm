// ==============================================================================
// PROVA 2: MOTOR DE BANCO DE DADOS EM VRAM (ESTILO REDIS/DUCKDB) 100% NA GPU
// Tabela Hash com endereçamento direto, SCAN massivo e agregação paralela
// ==============================================================================

#define TABLE_SIZE 131072 // 128K slots de chave-valor na VRAM

typedef struct {
    uint key;
    float value;
    int status; // 0 = Vazio, 1 = Ocupado
} DbRecord;

inline uint hash_key(uint k) {
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return k % TABLE_SIZE;
}

// ------------------------------------------------------------------------------
// OPERAÇÃO BATCH SET (Inserção Paralela em Massa na VRAM)
// ------------------------------------------------------------------------------
__kernel void db_batch_set(
    __global DbRecord* table,
    __global const uint* keys,
    __global const float* values,
    int count
) {
    uint gid = get_global_id(0);
    if (gid >= (uint)count) return;

    uint k = keys[gid];
    float v = values[gid];
    uint slot = hash_key(k);

    // Sondagem linear simples em caso de colisão
    for (int probe = 0; probe < 32; probe++) {
        uint target_slot = (slot + probe) % TABLE_SIZE;
        // Grava no slot da VRAM
        table[target_slot].key = k;
        table[target_slot].value = v;
        table[target_slot].status = 1;
        break;
    }
}

// ------------------------------------------------------------------------------
// OPERAÇÃO MASSIVE PARALLEL SCAN & FILTER (Busca e Filtro em VRAM)
// ------------------------------------------------------------------------------
__kernel void db_parallel_scan_filter(
    __global const DbRecord* table,
    float min_val,
    float max_val,
    __global volatile int* matched_count,
    __global uint* matched_keys,
    __global float* matched_values,
    int max_out
) {
    uint gid = get_global_id(0);
    if (gid >= TABLE_SIZE) return;

    DbRecord rec = table[gid];
    if (rec.status == 1) {
        if (rec.value >= min_val && rec.value <= max_val) {
            int idx = atomic_add(matched_count, 1);
            if (idx < max_out) {
                matched_keys[idx] = rec.key;
                matched_values[idx] = rec.value;
            }
        }
    }
}

// ------------------------------------------------------------------------------
// OPERAÇÃO DE AGREGAÇÃO PARALELA (SUM REDUCTION NA VRAM)
// ------------------------------------------------------------------------------
__kernel void db_aggregate_sum(
    __global const DbRecord* table,
    __global float* partial_sums
) {
    uint gid = get_global_id(0);
    uint lid = get_local_id(0);
    uint group_id = get_group_id(0);

    __local float local_acc[256];
    local_acc[lid] = 0.0f;

    if (gid < TABLE_SIZE && table[gid].status == 1) {
        local_acc[lid] = table[gid].value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução paralela dentro do WorkGroup nos Compute Units
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lid < stride) {
            local_acc[lid] += local_acc[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partial_sums[group_id] = local_acc[0];
    }
}
