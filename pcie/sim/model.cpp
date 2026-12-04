// model.cpp : factory for one Verilated build of welsi_dev_top.
// Compiled once per build with
//   -DWELSI_VTOP=Vwelsi24 -DWELSI_VTOP_H='"Vwelsi24.h"' -DWELSI_MAKE=welsi_make_dev24 -DWELSI_BW=24
// (and the same for Vwelsi16), so that both builds can live in one binary (welsi-play).
#include "verilated.h"
#include WELSI_VTOP_H
#include "dev_model.h"

welsi_dev *WELSI_MAKE(const welsi_host_ops_t *ops) {
  return new WelsiDev<WELSI_VTOP>(ops, WELSI_BW);
}
