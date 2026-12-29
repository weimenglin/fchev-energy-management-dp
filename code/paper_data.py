"""The paper's six driving cycles (Sec. 4.1) as speed and power-demand traces."""
import os
import numpy as np
from fchev_model import Params, load_cycle, power_demand, DATA_DIR
from digitise_cycles import smooth

TRAIN = ["ARTEMIS Urban", "FTP-75", "CCBC", "HWFET"]
TEST = ["Cycle I", "Cycle II"]
FTP_START = 16            # Fig. 6 shows FTP-75 from its 16th second on
DIGITISED = {"ARTEMIS Urban": "artemis_urban_digitised.csv", "CCBC": "ccbc_digitised.csv",
             "Cycle II": "cycle2_digitised.csv"}


def speed(name, kernel="3-tap"):
    if name == "Cycle I":
        return load_cycle("US06")[1]
    if name == "HWFET":
        return load_cycle("HWFET")[1]
    if name == "FTP-75":
        return load_cycle(os.path.join(DATA_DIR, "ftpcol.txt"))[1][FTP_START:]
    v = np.loadtxt(os.path.join(DATA_DIR, DIGITISED[name]), delimiter=",")[:, 1]
    return smooth(v, kernel)


def cycle(name, par=None, kernel="3-tap"):
    """v (N+1 samples), v_t and P_dem,t of the N decision steps."""
    v = speed(name, kernel)
    d = power_demand(v, par or Params())
    return {"v": v, "vt": d["v_mid"], "pd": d["p_dem"]}
