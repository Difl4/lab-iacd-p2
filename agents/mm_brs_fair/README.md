# mm_brs_fair

O [`mm_brs_fast`](../mm_brs_fast) com um bónus para **não perder contacto com a fronteira enquanto temos menos do que
a parte justa**. A procura é a mesma; só muda a folha:

    território nosso − dos adversários + W × fronteira × max(0, 1 − território nosso / parte justa)

- **Parte justa:** células livres ÷ riders vivos, contada uma vez por jogada do jogo.
- **Fronteira:** pares de células vizinhas, uma nossa e outra alcançada que não é nossa. Vale 0 quando ficamos fechados.
- Ao chegar à parte justa o bónus desaparece, e fechar deixa de custar. `W = 0` é o `mm_brs_fast`; `W = 2` por omissão.

**Porquê.** Na jogada em que os minimax se fecham já é tarde: lá fora só chegavam primeiro a 75–100 células
(`experiments/2026-12-02-mm-chambers`). O espaço perde-se antes, por isso a regra atua em todas as folhas.

Não usa as câmaras (`mm_brs_chambers`), para medir só este efeito.

**Verificação** (`tests/test_mm_brs_fair.py`, `tests/test_twins.py`): com `W = 0`, a mesma jogada e valor que o
`mm_brs_fast`; o valor da folha; `territory_front` igual nos dois gémeos. Custa 113–118 µs por folha, contra 71–81 µs do
território (com outros processos a correr).

**Resultados:** [`experiments/2026-12-02-mm-fair`](../../experiments/2026-12-02-mm-fair).

**Fontes.** A regra é nossa, sem fonte. A fronteira é a do "battlefront" do a1k0n (2010); a procura, a do `mm_brs_fast`.
