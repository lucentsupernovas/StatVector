# Multi-Dimensional PCA Elo Rating System

A skill-based Elo rating engine that projects match statistics into orthogonal skill dimensions using PCA and updates player ratings with Glicko-style uncertainty scaling.

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the PCA projection model (run statvector-init.py)
3. Run a match simulation and update player ratings (run statvector-process.py)
4. Analyse results (typically printed after a match, but also found in players_state.parquet)

## Theory:
Each dimension, as created from statvector-init, represents an orthogonal stat. statevector-process produces a vector representation in high dimensional space of what skills an individual player excels at. The vector of the player is L1 normalised to one, scaled by an ‘Elo’ scalar multiplier (overall strength).

The code deduces the overall skill of a team (through vector addition of all 5 players to produce a ‘team vector’), through:
Standardising ALL team SKILL (not like round time) stats and plugged into PCA
Truncating all PCA dimensions with eigenvalue < 0.7 (Kaiser’s criterion)
Ensuring positive end results in better play and retain eigenvalue scaling

statvector-process predicts which team wins in a specific dimension by comparing their magnitudes (all their vectors, including remultiplication by each scalar Elo) in that dimension. Following a logistic sigmoid, statvector-process can estimate how often one team should win over the other.

Now statvector-process can compare the prediction to what actually happened, and due to the knowledge of each and every player's own personal vector (which collectively summed to the team), statvector-process can selectively punish or reward based on who performed in their niche. For instance, a person who specialised in dimension 1 in their entire team but had their team upset in that dimension receives significantly more punishment than someone who specialised in dimension 2 but their team performed equal or greater than what the sigmoid predicted. 

Finally, statvector-process multiplies or divides (divide for gamewin-dimensionwin/gamelost-dimensionlost, multiply for gamewin-dimensionlost/gamelost-dimensionwin) the reward based on rounds_won/(rounds_won + rounds_lost). It is then added or subtracted across all personal dimensions and renormalised to generate post-game Elo.

