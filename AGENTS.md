# AGENTS.md — Protocolo Global: Corretor Cego & Nim 2.2+ Primario

Universal agent configuration following the open `agents.md` specification.

## MANDATO ZERO: MELHORIA AUTOMATICA DE PROMPT COMPULSORIA
Ao receber QUALQUER pedido ou instrucao em linguagem natural para desenvolvimento, automacao, script ou refatoracao:

1. **DISPARO AUTOMATICO**: NUNCA inicie a implementacao sem antes refinar o prompt com a CLI nativa:
   ```bash
   corretor-cego prompt "<prompt_do_usuario>"
   ```
2. **CONTRATO DE ENGENHARIA**: Adote os requisitos ranqueados gerados pelo motor:
   - **P0**: Contratos inegociaveis, invariantes de seguranca e determinismo.
   - **P1**: Limites de memoria, latencia P99, timeouts e resiliencia a estresse.
   - **P2**: Otimizacoes de binario e ergonomia.
3. **LINGUAGEM PRIMARIA**: **Nim 2.2+** obrigatorio (`--mm:orc`, zero dependencias externas, compilador nativo). Go e Rust atuam exclusivamente como oraculos de referencia.
4. **CICLO DE VALIDACAO CEGA**:
   - `corretor-cego next`: Inicia a rodada de melhoria.
   - `corretor-cego bundle`: Gera o pacote isolado sem `src/`.
   - `corretor-cego record`: Registra o veredito do auditor independente.
   - `corretor-cego status`: Verifica se a condicao de parada foi atingida.
5. **CRITERIO DE CONCLUSAO**: NUNCA considere a tarefa pronta sem atingir **0 Defeitos Criticos** comprovados em testes de caixa-preta.
