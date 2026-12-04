// ==============================================================================
// PROVA 3: SISTEMA DE ARQUIVOS VIRTUAL POSIX (GPUfs) 100% NA VRAM
// Formatação, Inodes, Alocação de Blocos, g_create, g_write, g_read e g_stat
// ==============================================================================

#define BLOCK_SIZE 256
#define MAX_BLOCKS 1024
#define MAX_INODES 64
#define DIRECT_BLOCKS 4

typedef struct {
    int magic;              // Número mágico do FS (0x47505546 = 'GPUF')
    int total_blocks;       // 1024 blocos
    int free_blocks;        // Contador de blocos livres
    int total_inodes;       // 64 inodes
    int free_inodes;        // Contador de inodes livres
    int block_size;         // 256 bytes por bloco
} SuperBlock;

typedef struct {
    int inode_id;           // Identificador único
    int file_type;          // 1 = Arquivo regular, 2 = Diretório
    int file_size;          // Tamanho em bytes
    int blocks_allocated;   // Quantidade de blocos alocados
    int direct_blocks[DIRECT_BLOCKS]; // Ponteiros para blocos de dados
    int mode;               // Permissões POSIX (ex: 0644)
} GpuInode;

// ------------------------------------------------------------------------------
// OPERAÇÃO 1: FORMATAÇÃO DO SISTEMA DE ARQUIVOS NA VRAM
// ------------------------------------------------------------------------------
__kernel void vfs_format(
    __global SuperBlock* sb,
    __global GpuInode* inodes,
    __global uchar* data_blocks
) {
    if (get_global_id(0) != 0) return;

    sb->magic = 0x47505546; // 'GPUF'
    sb->total_blocks = MAX_BLOCKS;
    sb->free_blocks = MAX_BLOCKS;
    sb->total_inodes = MAX_INODES;
    sb->free_inodes = MAX_INODES;
    sb->block_size = BLOCK_SIZE;

    for (int i = 0; i < MAX_INODES; i++) {
        inodes[i].inode_id = -1; // Livre
        inodes[i].file_type = 0;
        inodes[i].file_size = 0;
        inodes[i].blocks_allocated = 0;
        for (int b = 0; b < DIRECT_BLOCKS; b++) {
            inodes[i].direct_blocks[b] = -1;
        }
    }
}

// ------------------------------------------------------------------------------
// OPERAÇÃO 2: POSIX g_create e g_write (CRIAÇÃO E GRAVAÇÃO DE ARQUIVO NA VRAM)
// ------------------------------------------------------------------------------
__kernel void vfs_create_and_write(
    __global SuperBlock* sb,
    __global GpuInode* inodes,
    __global uchar* data_blocks,
    int target_inode_idx,
    __global const uchar* input_data,
    int data_len,
    __global int* result_code
) {
    if (get_global_id(0) != 0) return;

    if (target_inode_idx < 0 || target_inode_idx >= MAX_INODES) {
        *result_code = -1; // Erro de índice
        return;
    }

    // Aloca o Inode
    inodes[target_inode_idx].inode_id = target_inode_idx + 1000;
    inodes[target_inode_idx].file_type = 1; // Arquivo regular
    inodes[target_inode_idx].file_size = data_len;
    inodes[target_inode_idx].mode = 0644; // rw-r--r--
    sb->free_inodes--;

    // Aloca blocos necessários
    int blocks_needed = (data_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks_needed > DIRECT_BLOCKS) blocks_needed = DIRECT_BLOCKS;

    inodes[target_inode_idx].blocks_allocated = blocks_needed;

    int bytes_remaining = data_len;
    int src_offset = 0;

    for (int b = 0; b < blocks_needed; b++) {
        int block_num = target_inode_idx * DIRECT_BLOCKS + b; // Alocador linear
        inodes[target_inode_idx].direct_blocks[b] = block_num;
        sb->free_blocks--;

        int chunk = (bytes_remaining > BLOCK_SIZE) ? BLOCK_SIZE : bytes_remaining;
        int dst_offset = block_num * BLOCK_SIZE;

        for (int i = 0; i < chunk; i++) {
            data_blocks[dst_offset + i] = input_data[src_offset + i];
        }

        src_offset += chunk;
        bytes_remaining -= chunk;
    }

    *result_code = 0; // Sucesso
}

// ------------------------------------------------------------------------------
// OPERAÇÃO 3: POSIX g_read (LEITURA DO ARQUIVO DA VRAM)
// ------------------------------------------------------------------------------
__kernel void vfs_read(
    __global const SuperBlock* sb,
    __global const GpuInode* inodes,
    __global const uchar* data_blocks,
    int target_inode_idx,
    __global uchar* output_data,
    __global int* bytes_read_out
) {
    if (get_global_id(0) != 0) return;

    if (target_inode_idx < 0 || target_inode_idx >= MAX_INODES || inodes[target_inode_idx].inode_id == -1) {
        *bytes_read_out = -1; // Arquivo não encontrado
        return;
    }

    int total_bytes = inodes[target_inode_idx].file_size;
    int bytes_left = total_bytes;
    int dst_offset = 0;

    for (int b = 0; b < inodes[target_inode_idx].blocks_allocated; b++) {
        int block_num = inodes[target_inode_idx].direct_blocks[b];
        int chunk = (bytes_left > BLOCK_SIZE) ? BLOCK_SIZE : bytes_left;
        int src_offset = block_num * BLOCK_SIZE;

        for (int i = 0; i < chunk; i++) {
            output_data[dst_offset + i] = data_blocks[src_offset + i];
        }

        dst_offset += chunk;
        bytes_left -= chunk;
        if (bytes_left <= 0) break;
    }

    *bytes_read_out = total_bytes;
}
