# DeepChronos on DARPA 2000 LLDOS 1.0, temporal and context logic (T+R), with a history of the earlier flows.
#   Options: --data_history address|linked|network --logic_phase_by lstm
#   Order:   the phases come in order.
#   Phase:   the LSTM gives the phase, and the logic accepts the current one and the next one.
# The same logic as history_phases in rules.py.
#   X: the window, input of the LSTM.
#   C: the context, 0/1 attributes of the last flow of the window (AttackDataset.attributes).
# The LSTM has one output per phase. Here malicious stands for "the LSTM gives this phase": the program says
# which phases are accepted, and DeepChronos.classify moves the probability of the refused ones to benign.

nn(net1, [X], Z, [benign, malicious]) :: event(X, Z).

# Phases seen before the flow, in the history
flow(C, phase1_seen) :: seen(C, phase1).
flow(C, phase2_seen) :: seen(C, phase2).
flow(C, phase3_seen) :: seen(C, phase3).
flow(C, phase4_seen) :: seen(C, phase4).
flow(C, phase5_seen) :: seen(C, phase5).

# Attributes of the flow
flow(C, home_orig) :: home_orig(C).
flow(C, home_resp) :: home_resp(C).
flow(C, icmp) :: icmp(C).
flow(C, tcp) :: tcp(C).
flow(C, udp) :: udp(C).
flow(C, sadmind_port) :: sadmind_port(C).
flow(C, telnet_port) :: telnet_port(C).
flow(C, privileged_port) :: privileged_port(C).
flow(C, non_privileged_port) :: non_privileged_port(C).

attack_phase(phase1).
attack_phase(phase2).
attack_phase(phase3).
attack_phase(phase4).
attack_phase(phase5).

# What a flow of each phase looks like
ext_orig(C) :- not(home_orig(C)).
ext_resp(C) :- not(home_resp(C)).
icmp_req(C) :- ext_orig(C), home_resp(C), icmp(C).
icmp_resp(C) :- home_orig(C), ext_resp(C), icmp(C).
udp_req(C) :- ext_orig(C), home_resp(C), udp(C).
tcp_req(C) :- ext_orig(C), home_resp(C), tcp(C).
sadmind_req(C) :- udp_req(C), (sadmind_port(C) ; non_privileged_port(C)).
telnet_req(C) :- tcp_req(C), telnet_port(C).
privileged_action(C) :- tcp(C), privileged_port(C).
phase_rule(C, phase1) :- icmp_req(C).
phase_rule(C, phase2) :- sadmind_req(C) ; icmp_resp(C).
phase_rule(C, phase3) :- sadmind_req(C) ; telnet_req(C).
phase_rule(C, phase4) :- telnet_req(C) ; privileged_action(C).
phase_rule(C, phase5) :- ext_resp(C).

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

# The phases that the logic accepts
next_attack_phase(C, Phase) :- attack_phase(Phase), at(C, Phase).
next_attack_phase(C, Next) :- follows(Phase, Next), at(C, Phase).

multi_step(X, C, NextPhase) :-
    next_attack_phase(C, NextPhase),
    phase_rule(C, NextPhase),
    event(X, malicious).

multi_step(X, C, benign) :-
    not((attack_phase(NextPhase), multi_step(X, C, NextPhase))).
