#!/usr/bin/env bash
# Fetch Lac de Madine water polygon (broad tags) from reachable Overpass mirrors.
Q='[out:json][timeout:25];(way["name"~"Madine",i]["natural"="water"](48.85,5.60,49.00,5.85);way["name"~"Madine",i]["landuse"="reservoir"](48.85,5.60,49.00,5.85);way["name"~"Madine",i]["water"~"lake|reservoir|pond"](48.85,5.60,49.00,5.85);relation["name"~"Madine",i]["natural"="water"](48.85,5.60,49.00,5.85);relation["name"~"Madine",i]["landuse"="reservoir"](48.85,5.60,49.00,5.85);relation["name"~"Madine",i]["water"~"lake|reservoir|pond"](48.85,5.60,49.00,5.85););out geom;'
for EP in \
  "https://overpass.osm.ch/api/interpreter" \
  "https://overpass.kumi.systems/api/interpreter" \
  "https://maps.mail.ru/osm/tools/overpass/api/interpreter"; do
  code=$(curl -sS --max-time 40 -A "Mozilla/5.0" -o /tmp/osm.json \
    -w "%{http_code}" "$EP" --data-urlencode "data=$Q" 2>/dev/null || echo 000)
  n=$(grep -c '"type"' /tmp/osm.json 2>/dev/null || echo 0)
  echo "$EP -> HTTP $code, $(wc -c < /tmp/osm.json 2>/dev/null) bytes, $n elements"
  if [ "$code" = "200" ] && [ "${n:-0}" -gt 2 ]; then
    cp /tmp/osm.json /root/madine/madine_osm.json
    echo SAVED
    break
  fi
done
