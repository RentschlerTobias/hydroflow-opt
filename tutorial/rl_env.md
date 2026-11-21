# Modul `rl_env` — Gymnasium-Umgebung für Design-Vorschläge

Pfad: `/hkfs/work/workspace/scratch/st_ac136362-ws_hydrostack/repos/hydroflow-opt/src/hydroflow_opt/rl_env.py`
Repository: `hydroflow-opt` (Fork `ihs-ustutt/hydroflow-opt`)

## Warum dieses Modul existiert

Der RL-Agent soll keinen pygmo- oder SB3-Code kennen. Er sieht nur eine
Gymnasium-Umgebung:

```text
reset()  -> Observation des aktuellen Champions
step(a)  -> ein Design x, eine Zielfunktionsauswertung f(x), ein Reward
```

Damit ist das Modul unabhängig von pygmo, SB3 und dem Framework testbar.
Später verbindet `RLProposalUDA` in `rl/proposal.py` diese Umgebung mit einer
`pg.population`.

## Datenfluss

```text
Champion x, f
      |
      v
DesignEnv.reset() -----------------------------> Observation
      |
      v
Policy a in [-1, 1]^n
      |
      v
decode_action(a, x, lb, ub, sigma) -> x_neu
      |
      v
evaluate(x_neu) -> f_neu          (genau ein Aufruf pro step)
      |
      v
reward_from_objective(f_neu, f) -> r
      |
      v
candidates.append((x_neu, [f_neu]))
```

`evaluate` ist im späteren Betrieb `pop.problem.fitness`. Damit laufen
RL-Auswertungen durch denselben Kandidaten-, Cache- und Penalty-Pfad wie DE.

## Funktionen und Reihenfolge

| Funktion | Schwierigkeit | hängt ab von |
|---|---|---|
| `normalize` | given | — |
| `decode_action` | easy | — |
| `reward_from_objective` | easy | — |
| `DesignEnv.__init__` | easy | `normalize` (nur indirekt) |
| `DesignEnv._observation` | easy | `normalize` |
| `DesignEnv.reset` | easy | `_observation` |
| `DesignEnv.step` | medium | `decode_action`, `reward_from_objective`, `_observation` |
| `DesignEnv.close` | given | — |

## Verträge

- `step` ruft `evaluate` **genau einmal** auf. Der UDA muss pro Generation
  genau `population_size` Schritte machen, sonst passen die
  Kandidaten-IDs im Checkpoint nicht.
- `candidates` enthält `(x, [f])`-Tupel, also das pygmo-Fitnessformat.
- `terminated` ist immer `True`: Es gibt keine zeitliche Episode.
- `parents` ist eine Liste von `(x, f)`-Paaren bereits bewerteter
  Individuen. `reset` nimmt sie der Reihe nach und läuft am Ende wieder
  von vorn, sodass `len(parents)` Episoden jedes Individuum genau einmal
  abdecken.
- Der aktuelle Elternpunkt (`parent_x`, `parent_f`) wird in `step`
  **nicht** verändert. Erst der nächste `reset` wählt den nächsten.
- `observation_space` ist `Box(-1, 1, shape=(n + 2,))`:
  `n` normalisierte Designwerte in `[0, 1]`, ein skalierter
  Fitnesswert in `[-1, 1]` und die relative Position des Werts
  zwischen bestem und schlechtestem Elternpunkt in `[0, 1]`
  (`0` = bester, `1` = schlechtester).
- Der Reward ist relativ: `(f_parent - f_neu) / max(|f_parent|, 1e-12)`,
  geclippt auf `[-10, 10]`. Fehlgeschlagene Auswertungen (`>= 1e12 / 2`)
  ergeben `-10`.

## Fehlerfälle

| Fall | Erwartung |
|---|---|
| Shapes von `action`, `parent_x`, `lb`, `ub` verschieden | `ValueError` |
| `sigma < 0` | `ValueError` |
| `lb >= ub` | `ValueError` in `__init__` |
| `parents` leer | `ValueError` in `__init__` |
| ein `parent_x` außerhalb der Bounds | `ValueError` in `__init__` |
| `f_ref <= 0` | `ValueError` in `__init__` |
| `f_new` nicht endlich | Reward `-reward_clip` |
| `reset` | ruft `evaluate` **nicht** auf |

## Iron/Neovim

```bash
source ~/pe
cd /hkfs/work/workspace/scratch/st_ac136362-ws_hydrostack/repos/hydroflow-opt
nvim tutorial/rl_env_tutorial.py
```

- `<leader>It` startet den REPL (muss `~/py312-dtoo/bin/python3` sein).
- `<leader>Ib` sendet den `# %%`-Block unter dem Cursor.
- Alle Blöcke 1-19 laufen grün. Block 15 prüft zusätzlich
  `gymnasium.utils.env_checker.check_env`, Block 19 die Rotation
  durch alle Elternpunkte.

## Status

`rl_env.py` ist vollständig implementiert. Die Erklärungen stehen als
Docstrings in den Funktionen.
