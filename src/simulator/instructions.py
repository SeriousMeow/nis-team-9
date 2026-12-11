RECEIVES = frozenset({"r", "rrc", "rrs", "rrcs", "rcs"})
SENDS = frozenset({"s", "rrs", "rrcs", "rcs"})
READS_SOURCE = frozenset({"s", "cpy", "re", "rrc", "rrs", "rrcs"})
WRITES_DESTINATION = frozenset({"r", "cpy", "re", "rrc", "rrcs", "rcs"})
SUPPORTED_INSTRUCTIONS = RECEIVES | SENDS | READS_SOURCE | WRITES_DESTINATION | {"nop"}
