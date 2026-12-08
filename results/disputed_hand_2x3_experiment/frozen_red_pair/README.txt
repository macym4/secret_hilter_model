Frozen paired red-policy experiment

Continuations: 128 total, 32 matched seeds per branch per configuration. Seed range 20261206 through 20261237. All runs completed. Configurations silence_20pp and silence_0pp differ only in agents.SILENCE_SUSPICION_INCREMENT (0.2 vs 0.0).
All continuations use exact independent-ballot aggregation, the chaos-complete election horizon, outcome-based card choices, personality off, contextual sustained silence, and ballot learning OFF. Shared-role sampling is also OFF. A runtime guard rejects any attempt to enable ballot learning.
Source code is physically frozen under source_snapshot. freeze.json contains SHA-256 hashes; each configuration includes resolved_settings.json, resolved_policy_parameters.json, resolved_config.json, and saved post-Daniel and post-response checkpoints. No older outputs were overwritten.
Each configuration branches by deep-copying the same post-Daniel-report checkpoint. Daniel reported RRB/RB after Jerry enacted red from RB. The sensitivity checkpoint has identical commands and pre-response own/public posteriors. Only the silence increment setting differs.
Every seed uses the same shuffled nine-red/five-blue remainder across both branches and both configurations. Actual decks and continuation commands are saved. Every silence continuation is checked to contain no opening-hand report by Jerry during that discussion.

First election results, in BOTH configurations: both pass 0; both fail 32; lie only passes 0; silence only passes 0. Natural ticket differences: none. Every first ticket is Jerry president/Ryan chancellor, board R1 B0, tracker 0, ballots Daniel No/Jerry Yes/Ryan Yes/Keegan No/Kristof No/Hanem No.
Fascist wins: 0/32 in each of the four configuration/branch combinations. This is a result for the fixed fixture, not a population win-rate estimate.

Export definitions: paired_outcomes.csv has one row per configuration, seed and branch (128 rows); each configuration also has outcomes.csv (64 rows). All later metrics exclude the scripted opening government and include the first post-opening ticket. eligible_chancellor_opportunities counts nomination events at which that player was a legal candidate; president_nomination_opportunities counts their turns making a nomination; chancellor_nominations counts being selected. Ticket counts include either presidential or chancellor service. either_tickets_* counts each ticket once, even if both Jerry and Ryan serve. Trial JSON retains every ticket and ballot.

Silence rule: with contextual_silence true, a report_decline or question_dodge adds 20 percentage points to an uncertain listener posterior that the speaker belongs to the fascist team. Ordinary conversational_pass events, including the six scripted setup passes, do not receive this increment. report_decline means declining the required initial report; question_dodge means silence with a pending question or accusation. Each qualifying event can apply the increment again. Exactly known zero/one probabilities remain fixed, and saturation is capped at 1-1e-9. The update redistributes role-world weights; it can therefore also change suspicion of other people.
Jerry initial decline has no pending accusation and incurs no accusation credibility penalty. It still receives the deliberate-silence suspicion increment. The declined source is blocked from hand reporting until that discussion ends. Subsequent direct-question dodges can have their normal effects.
The zero-point sensitivity disables this increment for ALL qualifying silence events throughout the game and in inference, not just Jerry initial response. Sustained refusal, report blocking, and other evidence remain active.

Separate saved-state forecast ablation: forecast_evaluation uses the same 18 historical cases for all methods, across seeds 20261206-20261208. Historical pre-vote beliefs are reconstructed with the archived historical inference model and held fixed; these are NOT the new continuation states or new continuation win outcomes. Baseline uses the already patched horizon and average-voter aggregation; exact uses frozen current aggregation; learning adds one-reveal ballot learning and the ensuing nomination. Each deciding voter No is fixed. No shared-role diagnostic is enabled. Actual next outcomes are used only to score predictions. Early cases repeat and are correlated.
{
  "old": {
    "n": 18,
    "brier": 0.23033075749358822,
    "accuracy": 0.6666666666666666
  },
  "exact": {
    "n": 18,
    "brier": 0.24772205001495365,
    "accuracy": 0.6666666666666666
  },
  "learning": {
    "n": 18,
    "brier": 0.1900581688708612,
    "accuracy": 0.6666666666666666
  }
}

Commands run from final_project_v03_suspicious_silence:
python results/disputed_hand_2x3_experiment/frozen_red_pair/run_pair.py
python results/disputed_hand_2x3_experiment/frozen_red_pair/forecast_evaluation/run_diagnostic.py

Seed 20261206 same-ticket trace: seed_20261206_trace.csv and per-configuration *_first_vote_trace.json (including numerical rejection assumptions).
