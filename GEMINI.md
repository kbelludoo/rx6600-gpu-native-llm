# PROTOCOLO MANDATORIO: CORRETOR CEGO & MELHORIA AUTOMATICA DE PROMPT

## MANDATO ZERO (DISPARO AUTOMATICO COMPULSORIO):
Ao receber QUALQUER instrucao, pedido de codigo, criacao de software, script, CLI, API ou refatoracao do operador:

1. **NUNCA comece a codificar ou responder com codigo diretamente.**
2. **Execute IMEDIATAMENTE no terminal a melhoria de prompt do Corretor Cego:**
   ```bash
   corretor-cego prompt "<prompt_do_operador>"
   ```
3. **Apresente ao operador a especificacao refinada** gerada pelo motor com os Requisitos P0 (Contratos Centrais), Metricas P1 (Performance & Robustez), P2 (Ergonomia) e as Assercoes de Teste de Caixa-Preta.
4. **Linguagem Obrigatoria**: Todo desenvolvimento novo DEVE ser construido estritamente em **Nim 2.2+** com `--mm:orc` ou `--mm:arc` e **zero dependencias externas**. Projetos em Rust/Go atuam unicamente como oraculos de referencia.
5. **Validacao Cega Compulsoria**:
   - Desenvolva os testes automatizados para cobrir todas as assercoes.
   - Empacote as evidencias com `corretor-cego bundle`.
   - Dispare o Corretor Cego independente sem acesso a `src/`.
   - Registre o veredito com `corretor-cego record`.
   - So declare o trabalho concluido quando `corretor-cego status` confirmar **Zero Defeitos Criticos**.
