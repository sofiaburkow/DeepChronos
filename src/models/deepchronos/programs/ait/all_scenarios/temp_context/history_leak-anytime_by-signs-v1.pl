# DeepChronos on AIT-LDS V2, temporal and context logic (T+R), with a history of the earlier flows.
#   Options: --data_history address|linked|network --logic_leak anytime --logic_phase_by signs --logic_signs v1
#   Order:   the leak (phase1) can come at any time, the others in order.
#   Phase:   a flow starts the next phase if it has the sign of it, else it is of the current phase.
# The same logic as history_phases in rules.py.
#   X: the window, input of the LSTM.
#   C: the context, 0/1 attributes of the last flow of the window (AttackDataset.attributes).

nn(net1, [X], Z, [benign, malicious]) :: event(X, Z).

# Phases seen before the flow, in the history
flow(C, phase2_seen) :: seen(C, phase2).
flow(C, phase3_seen) :: seen(C, phase3).
flow(C, phase4_seen) :: seen(C, phase4).

# Attributes of the flow
flow(C, home_orig) :: home_orig(C).
flow(C, home_resp) :: home_resp(C).
flow(C, tcp) :: tcp_proto(C).
flow(C, udp) :: udp_proto(C).
flow(C, dns_port) :: dns_port(C).
flow(C, http_port) :: http_port(C).
flow(C, https_port) :: https_port(C).
flow(C, large_upload) :: large_upload(C).
flow(C, long_query) :: long_query(C).
flow(C, leak_pair) :: leak_pair(C).
flow(C, from_victim) :: from_victim(C).

attack_phase(phase1).
attack_phase(phase2).
attack_phase(phase3).
attack_phase(phase4).

# What a flow of each phase looks like
int_to_int(C) :- home_orig(C), home_resp(C).
phase_rule(C, phase1) :- int_to_int(C), dns_port(C).
phase_rule(C, phase2) :- int_to_int(C), tcp_proto(C).
phase_rule(C, phase3) :- int_to_int(C), https_port(C).
phase_rule(C, phase4) :- int_to_int(C), tcp_proto(C), (http_port(C) ; https_port(C)).

# The order of the phases
follows(start, phase2).
follows(phase2, phase3).
follows(phase3, phase4).

# How far the attack is: the last phase seen, with all those before it and none after it
at(C, start) :- not(seen(C, phase2)), not(seen(C, phase3)), not(seen(C, phase4)).
at(C, phase2) :- seen(C, phase2), not(seen(C, phase3)), not(seen(C, phase4)).
at(C, phase3) :- seen(C, phase2), seen(C, phase3), not(seen(C, phase4)).
at(C, phase4) :- seen(C, phase2), seen(C, phase3), seen(C, phase4).

# Signs v1: what the first flow of a phase looks like
sign(C, phase2) :- not(dns_port(C)).
sign(C, phase3) :- tcp_proto(C), https_port(C), large_upload(C).
sign(C, phase4) :- from_victim(C).

# The leak: a long DNS query, or DNS between two machines that already had a leak
leak(C) :- udp_proto(C), dns_port(C), (long_query(C) ; leak_pair(C)).

# The phase of a malicious flow
moves_on(C, Phase) :- follows(Phase, Next), sign(C, Next).
next_attack_phase(C, phase2) :- at(C, start), not(leak(C)).
next_attack_phase(C, Phase) :- attack_phase(Phase), at(C, Phase), not(moves_on(C, Phase)), not(leak(C)).
next_attack_phase(C, Next) :- attack_phase(Phase), follows(Phase, Next), at(C, Phase), moves_on(C, Phase), not(leak(C)).
next_attack_phase(C, phase1) :- leak(C).

multi_step(X, C, NextPhase) :-
    next_attack_phase(C, NextPhase),
    phase_rule(C, NextPhase),
    event(X, malicious).

multi_step(X, C, benign) :-
    not((attack_phase(NextPhase), multi_step(X, C, NextPhase))).
