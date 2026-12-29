# DeepChronos on AIT-LDS V2, temporal logic (T), with a history of the earlier flows.
#   Options: --data_history address|linked|network --logic_leak anytime --logic_phase_by lstm --logic_signs v2
#   Order:   the leak (phase1) can come at any time, the others in order.
#   Phase:   the LSTM gives the phase, and the logic accepts it if the flow has its sign.
# The same logic as sign_phases in rules.py, with the signs ait_v2.
#   X: the window, input of the LSTM.
#   C: the context, 0/1 attributes of the last flow of the window (AttackDataset.attributes).
# The LSTM has one output per phase. Here malicious stands for "the LSTM gives this phase": the program says
# which phases are accepted, and DeepChronos.classify moves the probability of the refused ones to benign.

nn(net1, [X], Z, [benign, malicious]) :: event(X, Z).

# Phases seen before the flow, in the history
flow(C, phase2_seen) :: seen(C, phase2).
flow(C, phase3_seen) :: seen(C, phase3).

# Attributes of the flow
flow(C, home_orig) :: home_orig(C).
flow(C, home_resp) :: home_resp(C).
flow(C, tcp) :: tcp_proto(C).
flow(C, udp) :: udp_proto(C).
flow(C, dns_port) :: dns_port(C).
flow(C, https_port) :: https_port(C).
flow(C, vpn_port) :: vpn_port(C).
flow(C, leak_query) :: leak_query(C).
flow(C, no_size) :: no_size(C).
flow(C, large_upload) :: large_upload(C).
flow(C, scan) :: scan(C).

# What the history says about the two machines of the flow. The victim received an exploit, the attacker opened
# the VPN connection of the recon
flow(C, leak_pair) :: leak_pair(C).
flow(C, from_victim) :: from_victim(C).
flow(C, to_victim) :: to_victim(C).
flow(C, to_attacker) :: to_attacker(C).

attack_phase(phase1).
attack_phase(phase2).
attack_phase(phase3).
attack_phase(phase4).

int_to_int(C) :- home_orig(C), home_resp(C).

# The leak: a long DNS query, or a copy without a size between two machines that already had a leak
sign(C, phase1) :- udp_proto(C), dns_port(C), leak_query(C).
sign(C, phase1) :- udp_proto(C), dns_port(C), leak_pair(C), no_size(C).

# The recon: the attacker enters the VPN, or a machine scans the network
sign(C, phase2) :- int_to_int(C), udp_proto(C), vpn_port(C).
sign(C, phase2) :- int_to_int(C), scan(C).

# The exploit: after the recon a large upload to a web server, and then every request to that server
sign(C, phase3) :- seen(C, phase2), int_to_int(C), tcp_proto(C), https_port(C), large_upload(C).
sign(C, phase3) :- to_victim(C).

# The cracking: the victim opens a connection, or someone connects to the attacker after the exploit. A request to
# the victim can be of the exploit or of the cracking: the LSTM says which
sign(C, phase4) :- from_victim(C).
sign(C, phase4) :- seen(C, phase3), tcp_proto(C), to_attacker(C).
sign(C, phase4) :- to_victim(C).

# The phases that the logic accepts: those whose sign the flow has. With the sign of the leak, only the leak
next_attack_phase(C, phase1) :- sign(C, phase1).
next_attack_phase(C, phase2) :- sign(C, phase2), not(sign(C, phase1)).
next_attack_phase(C, phase3) :- sign(C, phase3), not(sign(C, phase1)).
next_attack_phase(C, phase4) :- sign(C, phase4), not(sign(C, phase1)).

multi_step(X, C, NextPhase) :-
    next_attack_phase(C, NextPhase),
    event(X, malicious).

multi_step(X, C, benign) :-
    not((attack_phase(NextPhase), multi_step(X, C, NextPhase))).
