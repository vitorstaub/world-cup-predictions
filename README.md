# Previsões da Copa do Mundo

Um modelo pequeno e legível que prevê uma única partida da Copa do Mundo de 2026. Você
informa duas seleções e ele devolve as probabilidades de vitória / empate / derrota —
nada mais elaborado, nada escondido atrás de um notebook.


```bash
python predict.py Brasil Haiti
```

```
  histórico    47.000 partidas   320 seleções   2006–2026

╭──────────────────── Brazil  vs  Haiti ────────────────────╮
│                                                           │
│  Brazil    █████████████████████░░░░░░░    74,9%          │
│  Empate    █████░░░░░░░░░░░░░░░░░░░░░░░    17,3%          │
│  Haiti     ██░░░░░░░░░░░░░░░░░░░░░░░░░░     7,8%          │
│                                                           │
╰────────── 2026-06-19  ·  Group C  ·  Philadelphia ────────╯
  palpite  Brazil  74,9%  (confiança alta)
```

A ordem das seleções não importa, e nomes em português funcionam — você pode digitar
`Brasil`, `Alemanha` ou `Arábia Saudita` (sem se preocupar com acentos ou maiúsculas) que
ele resolve para o nome usado na tabela.

## Como funciona

A maior parte do trabalho está nas features, não no modelo. Para cada partida ele monta:

- **Força.** Ratings Elo calculados do zero sobre todos os resultados internacionais
  desde 2006. Cada seleção começa em 1500 e troca pontos a cada jogo, com uma variação
  maior em goleadas e zebras. Esse único número carrega a maior parte do sinal.
- **Forma recente.** Taxa de vitória e saldo de gols móveis sobre os últimos 5 e 10
  jogos de cada seleção, além de quantos dias de descanso elas tiveram.
- **Confronto direto.** Como essas duas seleções específicas se saíram entre si antes.
- **Contexto.** Uma flag de campo neutro e um peso de competição, para que um jogo de
  Copa do Mundo valha mais que um amistoso.

Essas features alimentam um classificador **XGBoost** de três classes (vitória do
mandante, empate, vitória do visitante) que devolve as três probabilidades. Árvores com
gradient boosting são a ferramenta certa aqui: são dados tabulares com alguns milhares de
linhas úteis, exatamente onde o XGBoost bate tanto modelos lineares (ele acha as
interações sozinho) quanto redes neurais (que querem muito mais dados). E ainda treina em
segundos.

Dois detalhes mantêm tudo honesto:

- **Sem vazamento.** Toda feature de uma partida é calculada apenas com jogos disputados
  *antes* dela, então o modelo não consegue espiar o futuro.
- **Pontuação simétrica.** Os dados históricos carregam um sinal de mando de campo que
  não se aplica a uma sede neutra de Copa, então cada partida é pontuada nas duas
  orientações e as probabilidades são tiradas pela média.

A data, o grupo e o estádio da partida vêm da tabela de jogos de 2026 incluída no projeto
sempre que o par realmente faz parte da agenda do torneio.

## Instalação

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

O arquivo de resultados históricos (alguns MB) é baixado automaticamente na primeira vez
que você roda uma previsão e fica em cache em `data/` a partir daí.

## Opções

```
--date YYYY-MM-DD   pontua a partida em uma data específica (padrão: hoje)
--chart CAMINHO     salva um gráfico de barras de probabilidade em CAMINHO
--refresh           baixa novamente os dados de resultados
```

## Estrutura

```
src/worldcup/
├── data.py        # baixa, faz cache e normaliza os resultados
├── features.py    # features de Elo, forma e confronto direto
├── fixtures.py    # consulta da tabela de 2026 (data, grupo, estádio)
├── model.py       # treino e previsão simétrica
└── cli.py         # ponto de entrada da linha de comando
```

## Desenvolvimento

```bash
pip install pytest ruff
pytest
ruff check src tests
```

## O que ele (ainda) não faz

Ser honesto sobre isso importa mais do que o número de acurácia. O modelo avalia
*seleções*, não os onze jogadores em campo, então:

- Sem lesões, suspensões ou escalações.
- Sem expected goals (xG) — a estatística que de fato move os modelos modernos de
  futebol.
- Sem contexto de dentro do torneio, como uma seleção que só precisa de um empate para
  avançar.

Ele também tende a subestimar empates, como a maioria dos modelos de vitória/empate/
derrota — empates simplesmente não têm uma assinatura estatística clara. Futebol é um
esporte de poucos gols e muita variância, então avalie o modelo ao longo de uma temporada
de jogos pelo log loss, não por um resultado isolado.

## Dados

Os resultados históricos vêm do conjunto de dados público
[`martj42/international_results`](https://github.com/martj42/international_results).
A tabela de jogos é a agenda oficial de 2026.

## Licença

MIT — veja [LICENSE](LICENSE).
</content>
