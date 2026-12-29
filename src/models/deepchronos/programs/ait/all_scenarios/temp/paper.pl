# DeepChronos on AIT-LDS V2, temporal logic (T).
# Port of src/deepproblog/models/ait_temp.pl: the same rules, with the attributes of the flow as
# tensors instead of arguments, so that one circuit serves every flow.
#   X: the window, input of the LSTM.
#   C: the context, 0/1 attributes of the last flow of the window (AttackDataset.attributes).

nn(net1, [X], Z, [benign, malicious]) :: event(X, Z).

# Phases already seen for the source or the destination of the flow
flow(C, phase1_seen) :: seen(C, phase1).
flow(C, phase2_seen) :: seen(C, phase2).
flow(C, phase3_seen) :: seen(C, phase3).

attack_phase(phase1).
attack_phase(phase2).
attack_phase(phase3).
attack_phase(phase4).

next_attack_phase(C, phase1) :- not(seen(C, phase1)), not(seen(C, phase2)), not(seen(C, phase3)).
next_attack_phase(C, phase2) :- seen(C, phase1), not(seen(C, phase2)), not(seen(C, phase3)).
next_attack_phase(C, phase3) :- seen(C, phase1), seen(C, phase2), not(seen(C, phase3)).
next_attack_phase(C, phase4) :- seen(C, phase1), seen(C, phase2), seen(C, phase3).

multi_step(X, C, NextPhase) :-
    next_attack_phase(C, NextPhase),
    event(X, malicious).

multi_step(X, C, benign) :-
    not((attack_phase(NextPhase), multi_step(X, C, NextPhase))).
