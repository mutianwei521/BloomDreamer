#!/usr/bin/env bash
# Get Lac de Madine osm id from Nominatim, then its full polygon.
UA="USV-sim-setup/1.0 (research terrain build)"
set -x
curl -sS --max-time 30 -A "$UA" -H "Accept: application/json" \
  "https://nominatim.openstreetmap.org/search?q=Lac+de+Madine&format=jsonv2&limit=3" \
  -o /root/madine/nom_search.json
echo "search rc=$?"
python3 - <<'EOF'
import json
try:
    d = json.load(open("/root/madine/nom_search.json"))
    for e in d:
        print(e.get("osm_type"), e.get("osm_id"), e.get("display_name"))
except Exception as ex:
    print("parse fail:", ex, open("/root/madine/nom_search.json").read()[:200])
EOF
