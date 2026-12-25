#!/bin/bash
# 将从 Release 下载的 3 个分卷合并为完整的自包含 deb 并校验大小
# 用法：把 part0/part1/part2 与本脚本放在同一目录，然后 bash merge_parts.sh
set -e
OUT=gpu-benchmark-linux_0.4.4_amd64.deb
EXPECT=2716572050
for p in 0 1 2; do
  f="${OUT}.part${p}"
  [ -f "$f" ] || { echo "缺少分卷: $f"; exit 1; }
done
cat "${OUT}.part0" "${OUT}.part1" "${OUT}.part2" > "$OUT"
SIZE=$(stat -c '%s' "$OUT")
echo "合并完成: $OUT  ($SIZE bytes)"
if [ "$SIZE" -eq "$EXPECT" ]; then
  echo "[OK] 大小校验通过，可执行: sudo apt install ./$OUT"
else
  echo "[FAIL] 大小不符（期望 $EXPECT），分卷可能下载不完整，请重新下载"
  exit 1
fi
