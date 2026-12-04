# gpu-os-soberano - Especificacao de Paridade e Melhoria Continua

Este projeto foi adotado no **Protocolo do Corretor Cego** para evolucao deterministica e paridade comprovada.

## 1. PRIORIDADES (nesta ordem estrita, quando entrarem em conflito)
1. **Conformidade e Paridade:** Comportamento identico as referencias e oraculos em `references/`.
2. **Robustez a Falhas:** Zero panics, vazamentos de memoria ou excecoes nao tratadas em entradas hostis.
3. **Eficiencia e Desempenho:** Manter consumo de memoria (RSS) e latencia de execucao dentro do teto estipulado.
4. **Arquitetura Limpa:** Manutenibilidade e simplicidade do codigo em `src/`.

## 2. RESTRICOES RIGIDAS
- Todo o codigo executavel do projeto reside em `src/`.
- Nenhuma alteracao arbitraria nos arquivos de `references/` (a verdade canonica).
- Evidencias obrigatorias coletadas a cada rodada em `rounds/round-NN/evidence/`.

## 3. REFERENCIAS (`references/`)
- Contem as suites de teste, fixtures, contratos e outputs esperados do oraculo.

## 4. GERACAO DE EVIDENCIAS
O Construtor executa `nim r run_evidence.nim` a cada alteracao para gravar logs e metricas em `rounds/round-NN/evidence/`.

## 5. O CORRETOR CEGO (Avaliacao Isolada)
Instancia limpa de subagente que avalia apenas `critic_bundle/`:
- `CRITICO`: Falha em paridade com referencia, crash/panic, ou violacao de seguranca.
- `MEDIO`: Desvio secundario, regressao de desempenho ou consumo excessivo de memoria.
- `MENOR`: Formatacao sutil ou detalhes cosmeticos.

## 6. CRITERIO DE PRONTO
- `CRITICO == 0`
- `MEDIO <= 1`
