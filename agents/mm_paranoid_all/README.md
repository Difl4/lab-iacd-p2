# mm_paranoid_all

O `mm_paranoid`, mas o território conta com as cabeças de todos os riders vivos, não só com a minha e
as da equipa. No `mm_paranoid` os outros riders são só rasto, por isso uma zona a que um deles chega
primeiro conta como minha, e a procura entra em espaço que vai perder. Aqui esses riders continuam
parados e fora da procura, mas as suas cabeças também disputam as células: uma célula a que chegam
primeiro não é de ninguém que eu conte. A nota continua a ser o meu território − o da equipa.

**Fontes.** As do `mm_paranoid` (Sturtevant 2003, tese, §4.2); o território com todas as cabeças é o
que a folha do `mcts` já usa.

**Verificação.** `tests/test_paranoid_all.py`: sem riders fora da equipa joga como o `mm_paranoid`;
numa posição com um terceiro adversário junto da zona livre, a nota é menor do que sem ele.
