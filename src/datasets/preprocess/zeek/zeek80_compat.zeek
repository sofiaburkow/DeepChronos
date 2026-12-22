##! Reproduce the conn.log of Zeek 7.2 - 8.0 (used for the original DeepChronos datasets).
##!
##! Validated on AIT-LDS V2 santos: with this script Zeek 8.2 gives the same conn.log rows as
##! Zeek 8.0.4 on every sensor host. Older releases are unaffected (both changes are no-ops).
##!
##! 1. Zeek 8.2 added a packet analyzer for IGMP (IP protocol 2). Since then IGMP traffic is no
##!    longer logged as an "unknown_transport" connection, which removes flows and two one-hot
##!    features (proto=unknown_transport, ip_proto=2). Hand IGMP back to the default IP analyzer,
##!    after the IGMP module registered itself.
##!
##! 2. Zeek 8.2 registers analyzers on five more server ports. The core flips the direction of
##!    a connection whose handshake it missed when one endpoint uses a likely server port, so a
##!    lone RST from port 465 changes originator and responder, and hence its netflow label.
##!    Restore the set of likely server ports of Zeek 8.0. Since 8.2 the analyzers add their
##!    ports to the set in zeek_init, so the ports are removed after that.

const zeek82_server_ports = { 465/tcp, 1434/tcp, 3306/tcp, 4011/udp, 4754/udp };

event zeek_init() &priority=-10
	{
	PacketAnalyzer::register_packet_analyzer(PacketAnalyzer::ANALYZER_IP, 0x02,
	                                         PacketAnalyzer::ANALYZER_UNKNOWN_IP_TRANSPORT);

	for ( p in zeek82_server_ports )
		delete likely_server_ports[p];
	}
