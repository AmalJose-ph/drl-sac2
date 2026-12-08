# =============================================================
# test_parse_matched_case_output.py -- regression test for run_hybrid_eval's
# parser. Pins it to the per-hour 'MATCHED CASE: start_hour=H:00' tables,
# NOT the '=== name (n=..) ===' legacy summary block (each policy in that
# block draws its own uncontrolled random start_hour, so it cannot be used
# for a fair cross-policy comparison -- see parse_eval_output's docstring).
#
# Sample text below is a verbatim capture of a real evaluate.py run
# (models/sac_evcs_20260623_100650_rc_B_thermal_final, --dt-seconds 60
# --episode-steps 480 --ambient-tier 43 --seed 12345), not fabricated, so
# this test pins the parser to the ACTUAL output format.
#
# Amal Joseph & Benat Shaji | CUSAT 2026
# =============================================================

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from run_hybrid_eval import parse_matched_case_output, parse_eval_output, POLICIES  # noqa: E402

SAMPLE = """
=== learned  (n=2) ===
  success rate   : 100.0%
  final SOC      : 0.900
  episode length :    13.0
  energy cost    : Rs  115.51
  peak core T    :  47.5 C (max 47.5)
  runaway rate   :   0.0%
  SOH at end     : 0.99689
  mean reward    :   259.89

============================================================================================================
MATCHED CASE: start_hour=4:00  (ENTIRELY outside solar window (expensive) -- episode too short to cross the 09:00/16:00 boundary)
============================================================================================================
policy        succ%  finalSOC   len  cost(Rs)  %cheap-E  I_cheap    I_exp   E(kWh) minMargin(C) peakT(C)       SOH
learned        100%     0.900    13    115.51       0.0      nan    155.0    12.44          2.5     47.5   0.99689
hybrid         100%     0.900   313     60.77     100.0    140.9      0.0    12.16          2.6     47.4   0.99692
const_100A     100%     0.900    20    112.71       0.0      nan    100.0    12.14          4.5     45.5   0.99706
const_200A     100%     0.900    10    115.89       0.0      nan    200.0    12.49          1.1     48.9   0.99679
cc_cv          100%     0.900    24    110.62       0.0      nan     81.2    11.92          4.3     45.7   0.99700
rule_based     100%     0.900    17    111.70       0.0      nan    115.8    12.03          3.4     46.6   0.99703

============================================================================================================
MATCHED CASE: start_hour=10:00  (ENTIRELY within solar window (cheap) -- episode too short to cross the 09:00/16:00 boundary)
============================================================================================================
policy        succ%  finalSOC   len  cost(Rs)  %cheap-E  I_cheap    I_exp   E(kWh) minMargin(C) peakT(C)       SOH
learned        100%     0.900    13     60.46     100.0    150.9      nan    12.10          2.6     47.4   0.99692
hybrid         100%     0.900    13     60.46     100.0    150.9      nan    12.10          2.6     47.4   0.99692
const_100A     100%     0.900    20     60.69     100.0    100.0      nan    12.14          4.5     45.5   0.99706
const_200A     100%     0.900    10     62.40     100.0    200.0      nan    12.49          1.1     48.9   0.99679
cc_cv          100%     0.900    24     59.57     100.0     81.2      nan    11.92          4.3     45.7   0.99700
rule_based     100%     0.900    13     60.68     100.0    151.3      nan    12.14          2.9     47.1   0.99687

TARIFF-AWARENESS SIGNAL 1: % of charging energy delivered in cheap (solar) hours, per case
"""


def test_parses_both_hours():
    parsed = parse_matched_case_output(SAMPLE, policies=POLICIES)
    assert set(parsed.keys()) == {4.0, 10.0}


def test_extracts_all_policy_rows_per_hour():
    parsed = parse_matched_case_output(SAMPLE, policies=POLICIES)
    assert set(parsed[4.0].keys()) == {
        "learned", "hybrid", "const_100A", "const_200A", "cc_cv", "rule_based"}
    assert set(parsed[10.0].keys()) == {
        "learned", "hybrid", "const_100A", "const_200A", "cc_cv", "rule_based"}


def test_headline_split_is_per_hour_not_summary_block():
    """This is the actual bug being fixed: the '=== ===' block pins
    learned's cost to whatever ITS OWN random start_hour happened to be
    (here Rs 115.51, an expensive-hour value), with no hybrid entry to
    compare against at all -- there's only one 'learned' block, fixed at
    one regime. The matched-case parser must instead show BOTH the
    expensive-hour (h=4) and cheap-hour (h=10) costs, on equal footing,
    for every policy."""
    parsed = parse_matched_case_output(SAMPLE, policies=POLICIES)
    assert parsed[4.0]["learned"]["cost"] == 115.51
    assert parsed[4.0]["hybrid"]["cost"] == 60.77
    assert parsed[10.0]["learned"]["cost"] == 60.46
    assert parsed[10.0]["hybrid"]["cost"] == 60.46
    # the legacy summary-block parser, by contrast, can only ever see ONE
    # (uncontrolled-start_hour) value for 'learned' and has no 'hybrid' key
    # at all in this sample -- demonstrating why it can't be used for this.
    legacy = parse_eval_output(SAMPLE)
    assert "hybrid" not in legacy
    assert legacy["learned"]["cost"] == 115.51


def test_nan_current_fields_parsed_as_float_nan():
    parsed = parse_matched_case_output(SAMPLE, policies=POLICIES)
    import math
    assert math.isnan(parsed[4.0]["learned"]["i_cheap"])
    assert parsed[4.0]["learned"]["i_exp"] == 155.0


def test_policies_filter_excludes_unknown_names():
    parsed = parse_matched_case_output(SAMPLE, policies=["learned", "hybrid"])
    assert set(parsed[4.0].keys()) == {"learned", "hybrid"}


_TESTS = [
    test_parses_both_hours,
    test_extracts_all_policy_rows_per_hour,
    test_headline_split_is_per_hour_not_summary_block,
    test_nan_current_fields_parsed_as_float_nan,
    test_policies_filter_excludes_unknown_names,
]

if __name__ == "__main__":
    failures = 0
    for t in _TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(_TESTS) - failures}/{len(_TESTS)} passed")
    sys.exit(1 if failures else 0)
