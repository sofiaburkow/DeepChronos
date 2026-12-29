# DeepChronos on DARPA 2000 LLDOS 1.0, temporal logic (T), with a history of the earlier flows.
#   Options: --data_history address|linked|network
#   Order:   the phases come in order.
#   Phase:   a flow is of the current phase; the next one starts once a flow of it is in the history.
# The same logic as history_phases in rules.py.
#   X: the window, input of the LSTM.
#   C: the context, 0/1 attributes of the last flow of the window (AttackDataset.attributes).

nn(net1, [X], Z, [benign, malicious]) :: event(X, Z).

# Phases seen before the flow, in the history
flow(C, phase1_seen) :: seen(C, phase1).
flow(C, phase2_seen) :: seen(C, phase2).
flow(C, phase3_seen) :: seen(C, phase3).
flow(C, phase4_seen) :: seen(C, phase4).
flow(C, phase5_seen) :: seen(C, phase5).

attack_phase(phase1).
attack_phase(phase2).
attack_phase(phase3).
attack_phase(phase4).
attack_phase(phase5).

# The order of the phases
follows(start, phase1).
follows(phase1, phase2).
follows(phase2, phase3).
follows(phase3, phase4).
follows(phase4, phase5).

# How far the attack is: the last phase seen, with all those before it and none after it
at(C, start) :- not(seen(C, phase1)), not(seen(C, phase2)), not(seen(C, phase3)), not(seen(C, phase4)), not(seen(C, phase5)).
at(C, phase1) :- seen(C, phase1), not(seen(C, phase2)), not(seen(C, phase3)), not(seen(C, phase4)), not(seen(C, phase5)).
at(C, phase2) :- seen(C, phase1), seen(C, phase2), not(seen(C, phase3)), not(seen(C, phase4)), not(seen(C, phase5)).
at(C, phase3) :- seen(C, phase1), seen(C, phase2), seen(C, phase3), not(seen(C, phase4)), not(seen(C, phase5)).
at(C, phase4) :- seen(C, phase1), seen(C, phase2), seen(C, phase3), seen(C, phase4), not(seen(C, phase5)).
at(C, phase5) :- seen(C, phase1), seen(C, phase2), seen(C, phase3), seen(C, phase4), seen(C, phase5).

# The phase of a malicious flow
next_attack_phase(C, phase1) :- at(C, start).
next_attack_phase(C, Phase) :- attack_phase(Phase), at(C, Phase).

multi_step(X, C, NextPhase) :-
    next_attack_phase(C, NextPhase),
    event(X, malicious).

multi_step(X, C, benign) :-
    not((attack_phase(NextPhase), multi_step(X, C, NextPhase))).
