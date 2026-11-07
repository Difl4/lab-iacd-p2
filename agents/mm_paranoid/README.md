# mm_paranoid

O `mm_delay_loss` contra os `OPPONENTS = 2` oponentes mais próximos como uma só equipa (paranoico).
Em cada ronda eu escolho e a equipa escolhe as jogadas de todos os seus membros vivos, a saber a
minha. Nota: o meu território − a soma dos da equipa; vitória só com a equipa toda morta. Os outros
oponentes ficam parados. Cada membro multiplica as posições por 3: chega a 2–3 rondas no 128×128.

**Fontes.** Sturtevant 2003, tese: §4.2 (pág. 41 do PDF), §4.2.1 (defeitos) e §5.1.1 (págs. 54–56,
o alfa-beta poda menos com mais jogadores).

**Verificação.** `tests/test_paranoid.py`: com 1 oponente joga como o `mm_delay_loss`; numa posição em
que o 2.º oponente pode entrar na mesma célula que eu, com 1 oponente vai em frente e com 2 vira à
direita.

**Resultados.** Por medir.
