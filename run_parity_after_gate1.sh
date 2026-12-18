#!/bin/bash
# M9-S: run G2 parity only after G1 passes; no GPU overlap with the gate.
Q=/var/tmp/m9s-logs/status-g365-gate1.txt
for i in $(seq 1 400); do
  grep -q 'DONE-M9S-GATE1-FAIL' "$Q" 2>/dev/null && { echo GATE1-FAIL-skip-parity; exit 1; }
  grep -q 'DONE-M9S-GATE1' "$Q" 2>/dev/null && break
  sleep 15
done
grep -q 'DONE-M9S-GATE1' "$Q" 2>/dev/null || { echo NO-SENTINEL; exit 1; }
python3 /var/tmp/opt365/g365_parity.py > /var/tmp/m9s-logs/g365-parity.out 2>&1
echo PARITY_EXIT=$? >> /var/tmp/m9s-logs/g365-parity.out