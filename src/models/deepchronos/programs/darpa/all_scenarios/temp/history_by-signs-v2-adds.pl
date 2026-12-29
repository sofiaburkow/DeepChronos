# DeepChronos on DARPA 2000 LLDOS 1.0, temporal logic (T), with a history of the earlier flows.
#   Options: --data_history address|linked|network --logic_phase_by signs --logic_signs v2-adds
#   Order:   some signs need a phase in the history: the break-in by telnet, the DDoS.
#   Phase:   a flow is of the phase whose sign it has. A malicious flow without a sign is benign.
# The same logic as sign_phases in rules.py, with the signs darpa_v2 and darpa_certain.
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
flow(C, icmp) :: icmp_proto(C).
flow(C, tcp) :: tcp_proto(C).
flow(C, udp) :: udp_proto(C).
flow(C, sadmind_port) :: sadmind_port(C).
flow(C, telnet_port) :: telnet_port(C).
flow(C, rsh_port) :: rsh_port(C).
flow(C, non_privileged_port) :: non_privileged_port(C).
flow(C, no_answer) :: no_answer(C).
flow(C, long_session) :: long_session(C).
flow(C, flood) :: flood(C).

# What the history says about the two machines of the flow. The attacker swept, probed or attacked the network, the
# victim was attacked
flow(C, from_attacker) :: from_attacker(C).
flow(C, to_attacker) :: to_attacker(C).
flow(C, from_victim) :: from_victim(C).
flow(C, to_victim) :: to_victim(C).

attack_phase(phase1).
attack_phase(phase2).
attack_phase(phase3).
attack_phase(phase4).
attack_phase(phase5).

inbound(C) :- not(home_orig(C)), home_resp(C).
outbound(C) :- home_orig(C), not(home_resp(C)).
int_to_int(C) :- home_orig(C), home_resp(C).
sadmind_request(C) :- inbound(C), udp_proto(C), (sadmind_port(C) ; non_privileged_port(C)).
telnet_request(C) :- inbound(C), tcp_proto(C), telnet_port(C).

# The sweep: ICMP across the border
sign(C, phase1) :- icmp_proto(C), (inbound(C) ; outbound(C)).

# The probe: a request to sadmind, or the ICMP errors that come back
sign(C, phase2) :- sadmind_request(C).
sign(C, phase2) :- seen(C, phase2), outbound(C), icmp_proto(C).

# The break-in: sadmind does not answer (it was hacked), any later request to it, or telnet to see if it worked
sign(C, phase3) :- sadmind_request(C), non_privileged_port(C), no_answer(C).
sign(C, phase3) :- sadmind_request(C), seen(C, phase3).
sign(C, phase3) :- seen(C, phase2), telnet_request(C).

# The install: remote shells between the attacker and a victim, or a telnet session with some work in it
sign(C, phase4) :- tcp_proto(C), from_victim(C), to_attacker(C).
sign(C, phase4) :- tcp_proto(C), outbound(C), rsh_port(C).
sign(C, phase4) :- tcp_proto(C), inbound(C), to_victim(C), (not(telnet_port(C)) ; long_session(C)).

# The DDoS: after the install, a flood of connections to or from an outside machine
sign(C, phase5) :- seen(C, phase4), tcp_proto(C), not(int_to_int(C)), flood(C).

# The phase of a malicious flow: the latest phase whose sign it has
next_attack_phase(C, phase1) :- sign(C, phase1), not(sign(C, phase2)), not(sign(C, phase3)), not(sign(C, phase4)), not(sign(C, phase5)).
next_attack_phase(C, phase2) :- sign(C, phase2), not(sign(C, phase3)), not(sign(C, phase4)), not(sign(C, phase5)).
next_attack_phase(C, phase3) :- sign(C, phase3), not(sign(C, phase4)), not(sign(C, phase5)).
next_attack_phase(C, phase4) :- sign(C, phase4), not(sign(C, phase5)).
next_attack_phase(C, phase5) :- sign(C, phase5).

# The verdict: the LSTM says malicious, or the flow is from or to the attacker
attack(X, C) :- event(X, malicious).
attack(X, C) :- certain(C).
certain(C) :- from_attacker(C).
certain(C) :- to_attacker(C).

multi_step(X, C, NextPhase) :-
    next_attack_phase(C, NextPhase),
    attack(X, C).

multi_step(X, C, benign) :-
    not((attack_phase(NextPhase), multi_step(X, C, NextPhase))).
