// ==============================================================================
// MOTOR DE BUSCA CRIPTOGRÁFICA PARALELA 100% NA GPU (OpenCL C)
// O laço de teste, cálculo de hash e validação roda inteiramente no silício da placa
// ==============================================================================

// Função de Hash Paralela de 32-bits de alta dispersão (baseada em rotação de bits e XOR)
inline uint compute_hash(uint seed, uint nonce) {
    uint h = seed ^ nonce;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__kernel void run_parallel_crypto_search(
    uint base_seed,
    uint target_mask,          // Critério de dificuldade (ex: zeros mais significativos)
    uint iterations_per_thread,
    __global volatile int* found_flag,
    __global uint* winning_nonce,
    __global uint* winning_hash,
    __global ulong* total_hashes_done
) {
    uint gid = get_global_id(0);
    uint total_threads = get_global_size(0);
    uint start_nonce = gid * iterations_per_thread;

    ulong local_hashes = 0;

    for (uint i = 0; i < iterations_per_thread; i++) {
        // Se outra thread na GPU já encontrou a solução, encerra imediatamente
        if (*found_flag != 0) {
            break;
        }

        uint current_nonce = start_nonce + i;
        uint h = compute_hash(base_seed, current_nonce);
        local_hashes++;

        // Verifica se o hash atende à máscara de dificuldade (zeros mais significativos)
        if ((h & target_mask) == 0) {
            // Condição satisfeita! Grava a solução diretamente na VRAM
            int prev = atomic_xchg(found_flag, 1);
            if (prev == 0) {
                *winning_nonce = current_nonce;
                *winning_hash = h;
            }
            break;
        }
    }

    // Acumula total de operações realizadas
    atomic_add((__global volatile uint*)total_hashes_done, (uint)local_hashes);
}
