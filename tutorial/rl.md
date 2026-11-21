# Modul `hydroflow_opt.rl`

Dieses Modul verbindet drei Dinge:

- die Gymnasium-Umgebung `DesignEnv` aus `rl_env.py`,
- ein SB3-Modell (Default: SAC),
- den pygmo-Adapter `RLProposalUDA`.

Der Adapter ist eine pygmo-UDA: `evolve(pop)` bekommt eine
`pg.population`, nimmt jedes Individuum als Elternpunkt, erzeugt genau
`len(pop)` Designvorschlaege, bewertet sie ueber `pop.problem.fitness`
und ersetzt einen Elternpunkt nur dann, wenn sein eigener Nachkomme
besser ist (Eins-zu-eins-Selektion).

## Dateien

| Datei | Inhalt |
|---|---|
| `src/hydroflow_opt/rl/proposal.py` | `RLSpec`, SB3-Lebenszyklus, UDA |
| `src/hydroflow_opt/rl_env.py` | `DesignEnv` (fertig) |
| `tutorial/rl_tutorial.py` | Iron-Bloecke 1-10 |
| `tutorial/rl.md` | diese Datei |

## Reihenfolge

1. `_new_model` (easy)
2. `_load_or_create_model` (medium)
3. `_save_model` (easy)
4. `_replace_offspring` (medium)
5. `_collect_proposals` (medium)
6. `RLProposalUDA.get_state` (easy)
7. `RLProposalUDA.evolve` (hard)

Alle sieben Schritte sind implementiert; die Blöcke 1-10 laufen grün.

## Testablauf

```bash
source ~/pe
cd /hkfs/work/workspace/scratch/st_ac136362-ws_hydrostack/repos/hydroflow-opt
nvim tutorial/rl_tutorial.py
```

`<leader>It` startet den REPL, `<leader>Ib` sendet einen `# %%`-Block.

Die Bloecke bauen ein quadratisches pygmo-Problem, eine echte
`pg.population`, ein winziges SAC-Modell und rufen die UDA direkt auf.
Es ist kein CFD und kein `mp_island` noetig.

## Wichtige Invarianten

- **Genau `len(pop)` Auswertungen pro `evolve`.** Die Kandidaten-IDs im
  Runner haengen davon ab.
- **Modell nur auf Platte.** `pg.mp_island` picklet die UDA bei jedem
  Aufruf; ein Torch-Modell im Objekt waere zu gross und nicht sicher.
- **SB3-Schritzaehler:** Mit `reset_num_timesteps=False` addiert SB3
  den aktuellen Zaehler intern. Uebergib `len(pop)` als Anzahl neuer
  Schritte, nicht `model.num_timesteps + len(pop)`.
- **SAC/TD3 sind off-policy** und nutzen den Replay-Buffer. PPO ist
  on-policy und braucht `n_steps == len(pop)`.
- **Ein Thread pro Worker.** `torch.set_num_threads(1)` in `evolve`.
- **GPU:** bei `device="cuda"` pro Insel eine GPU pinnen.
