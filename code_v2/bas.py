"""Balancing-authority set for the extended audit (v2).
Rule (fixed before looking at any scheduling result): EIA-930 BAs with mean net
generation >= 1,000 MW over 2019-2025, fossil (coal+gas+oil) share >= 15% of
generation, reported demand, and >= 95% of hours present. The 14 BAs of v1 are kept."""
import sys as _s, os as _o; _s.path.insert(0,_o.path.dirname(_o.path.abspath(__file__))); from paths import ROOT
TZ={"CISO":"America/Los_Angeles","BPAT":"America/Los_Angeles","PACE":"America/Denver","SRP":"America/Phoenix",
    "ERCO":"America/Chicago","MISO":"America/Chicago","SWPP":"America/Chicago","TVA":"America/Chicago",
    "PJM":"America/New_York","NYIS":"America/New_York","ISNE":"America/New_York","SOCO":"America/New_York",
    "DUK":"America/New_York","FPL":"America/New_York",
    # added in v2
    "IPCO":"America/Boise","BANC":"America/Los_Angeles","PNM":"America/Denver","SC":"America/New_York",
    "FMPP":"America/New_York","NWMT":"America/Denver","LDWP":"America/Los_Angeles","TEC":"America/New_York",
    "AECI":"America/Chicago","AZPS":"America/Phoenix","SCEG":"America/New_York","LGEE":"America/New_York",
    "NEVP":"America/Los_Angeles","FPC":"America/New_York","PSCO":"America/Denver","CPLE":"America/New_York",
    "TEPC":"America/Phoenix","JEA":"America/New_York","WALC":"America/Phoenix","PACW":"America/Los_Angeles",
    "PSEI":"America/Los_Angeles","AVA":"America/Los_Angeles","EPE":"America/Denver","PGE":"America/Los_Angeles",
    "SEC":"America/New_York","GRID":"America/Los_Angeles","WACM":"America/Denver"}
V1=["CISO","ERCO","PJM","MISO","SWPP","NYIS","ISNE","BPAT","SOCO","DUK","TVA","PACE","SRP","FPL"]
YEARS=list(range(2019,2026))
