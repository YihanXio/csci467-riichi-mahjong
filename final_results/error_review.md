# Final model error review

Run `python final_audit.py` after scoring the frozen checkpoints to reconstruct the sampled cases. This review used a uniform sample without replacement of 50 from 8,386 test mismatches (seed 20261207).

- 45 choices disagree on the tile of an ordinary discard. Of those, 14 tie on shanten and ukeire. Under the heuristic ranking by shanten then ukeire, the model ranks better on 20 and worse on 11.
- Two predict riichi while selecting the same tile as the human (cases 15 and 44).
- Three decline a call (case 25 chi, cases 27 and 28 pon).
- 16 involve at least one opponent who declared riichi. That flag records context and does not identify the cause of a disagreement.

Case 3 (after calling 8s): 3s and North both leave shanten 1 and ukeire 11. Neither tile is dora or a value wind here. The tie demonstrates that exact choice and immediate efficiency are distinct.

Case 12 (own draw with a Green Dragon pon): the recorded 7m discard leaves 0/6. The model breaks the West pair and leaves 1/9. No opponent had declared riichi, so this is a useful hand-shape error to investigate.

Case 4 (one opponent in riichi): recorded 3s leaves 0/7, while the model breaks a Green Dragon triplet and leaves 1/13. The different choices may reflect risk as well as progress. We did not infer private intent or objective safety.

Case 25 (response to 9m): the selected model passes. The human uses 7m and 8m to make a sequence. The hand is already open and has a White Dragon pon, which supplies a yaku. The efficiency inputs are zero for both call and pass. Counterfactual post-call discard evaluation would expose useful direct features for this choice.

Case 32 (after pon): the model's 6s yields 0/4, while the human's 9m yields 1/31. This example is counted as a prediction error despite stronger immediate progress according to the heuristic.

Case 15 (own draw): both actions discard 3p, leaving 0/4. Only the model declares riichi. Evaluating tile and declaration decisions separately would reveal this pattern.
