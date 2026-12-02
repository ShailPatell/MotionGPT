# Evaluation prompts (from the HumanML3D test split)

These 10 captions are copied verbatim from the HumanML3D **test** split (`test.txt` ids, captions in `texts.zip` from
https://github.com/EricGuo5513/HumanML3D, MIT license). I chose one caption per action, from easy to hard. The motion
data was **not** used, only the text. Captions keep the annotators' wording and typos.

| # | HumanML3D id | Prompt (caption, verbatim) | Level | What to check |
|---|---|---|---|---|
| 1 | 000665 | a person walks forward. | easy | steady forward steps |
| 2 | 005425 | a man walks forward and then turns around and walks in the opposite direction. | easy | the turn is visible, direction reverses |
| 3 | 011055 | a person jumps up and down once. | easy | feet leave the ground, one jump |
| 4 | 014160 | a person waves with his right hand. | easy | right arm, not left |
| 5 | 013849 | a person is doing jumping jacks. | medium | arms and legs open together, repeated |
| 6 | 005854 | a man walks in a circle. | medium | the path actually curves |
| 7 | 012280 | a person runs forward and then stops | medium | speed changes, then still |
| 8 | 001840 | someone execures a roundhouse kick with their left foot. | medium | left leg kicks |
| 9 | 008343 | a man kneels down then stands back up. | hard | a knee reaches the floor, then rises |
| 10 | 004947 | a person sits down on the ground in lotus position then gets back up. | hard | hips reach the floor, then rises |

## How to run
Type each prompt into the client (or the Space) twice. The output is sampled, so the two runs differ.
For each run record: frames, matched (yes / partly / no), and a one-line note. Copy `results_template.csv` and fill it in.
Do not edit a prompt to get a better result; if you try a reworded prompt, record it as a separate row.
