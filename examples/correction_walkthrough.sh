#!/usr/bin/env bash
# 成批 token 更正 API 走查（可逐段复制，或直接运行：
#   BASE=http://127.0.0.1:8000 bash examples/correction_walkthrough.sh）
#
# 实测两条任务点名主线：
#   A. 更正唤醒领包：等待中的 claim 被更正 notify 唤醒，按更正后的队列重新封包；
#   B. 目标先封包导致整批退回：批次中一条已在未确认包内 -> 409 逐条回报，
#      同批另一条仍待领的样本也保持原状；查包/重领仍是原包体，凭原包号确认。
# 另含：旧序列不符整批保持原状。
set -u

BASE="${BASE:-http://127.0.0.1:8000}"
PY="${PYTHON:-python3}"
TMPDIR_RUN="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_RUN"' EXIT

PASS=0
FAIL=0

ok()   { echo "  ✅ $1"; PASS=$((PASS + 1)); }
bad()  { echo "  ❌ $1"; FAIL=$((FAIL + 1)); }

# 用法：json_has <file> <python-expr-on-json>  —— 表达式中 d 为解析后的 JSON
json_check() {
  local file="$1" expr="$2"
  "$PY" - "$file" "$expr" <<'PY'
import json, sys
path, expr = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as f:
    d = json.load(f)
assert eval(expr, {"d": d}), expr
PY
}

post_json() { # post_json <path> <json-body> <outfile> -> 打印 HTTP 状态码
  curl -sS -o "$3" -w '%{http_code}' \
    -X POST "$BASE$1" -H 'Content-Type: application/json' -d "$2"
}

echo "==> 0. 健康检查（交互文档：$BASE/docs）"
curl -sS "$BASE/healthz"; echo

TS="$(date +%s)"

# ===========================================================================
echo "==> A. 更正唤醒等待中的领包（pack_len=32, min_tokens=30, wait=5s）"
RID_A="corr-wake-${TS}"
CREATE_A=$(post_json /rounds "{\"round_id\":\"$RID_A\",\"pack_len\":32,\"min_tokens\":30,\"claim_wait_seconds\":5.0,\"max_unconfirmed_samples\":10}" "$TMPDIR_RUN/a_create.json")
[ "$CREATE_A" = "200" ] && ok "开轮 $RID_A HTTP $CREATE_A" || { bad "开轮失败 HTTP $CREATE_A"; cat "$TMPDIR_RUN/a_create.json"; exit 1; }

OLD6=$("$PY" -c 'import json; print(json.dumps([101]*6))')
NEW30=$("$PY" -c 'import json; print(json.dumps([201]*30))')
SUB_A=$(post_json "/rounds/$RID_A/samples" \
  "{\"sample_id\":\"corr-wake\",\"token_ids\":$OLD6}" "$TMPDIR_RUN/a_sub.json")
[ "$SUB_A" = "200" ] && ok "提交旧序列（6 个 101，长度 6 < min_tokens=30）" || bad "提交失败 $SUB_A"

# 发起领包：服务端发现组合不足 30，进入 Condition 等待。
curl -sS "$BASE/rounds/$RID_A/claim" > "$TMPDIR_RUN/a_claim.json" &
CLAIM_PID=$!
sleep 1.2

# 成批更正：旧序列 [101]*6 -> 新序列 [201]*30（达到 min_tokens 且 ≤ pack_len）。
CORR_A_BODY="{\"corrections\":[{\"sample_id\":\"corr-wake\",\"old_token_ids\":$OLD6,\"new_token_ids\":$NEW30}]}"
CORR_A=$(post_json "/rounds/$RID_A/samples/correct" "$CORR_A_BODY" "$TMPDIR_RUN/a_corr.json")
echo "  更正响应 HTTP $CORR_A："; "$PY" -m json.tool "$TMPDIR_RUN/a_corr.json" | sed 's/^/    /'
[ "$CORR_A" = "200" ] && ok "更正批次 200 生效" || bad "更正批次返回 $CORR_A"
if json_check "$TMPDIR_RUN/a_corr.json" 'd["applied"] is True and d["corrections"][0]["queue_position"]==0 and d["corrections"][0]["seq"]==1 and d["corrections"][0]["old_length"]==6 and d["corrections"][0]["new_length"]==30'; then
  ok "回执保留 seq=1 / 队列排位 0，长度 6->30"
else
  bad "更正回执排位/序号/长度不符"
fi

wait "$CLAIM_PID" || true
echo "  被唤醒的领包响应摘要："
"$PY" - "$TMPDIR_RUN/a_claim.json" <<'PY' | sed 's/^/    /'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"status={p.get('status')} package_no={p.get('package_no')} "
      f"samples={[s['sample_id'] for s in p.get('samples', [])]} "
      f"wait_ms={p.get('wait_ms')} real={p.get('real_token_count')} "
      f"padding={p.get('padding_count')}")
print("token_ids 前 32 =", p.get("token_ids"))
PY
if json_check "$TMPDIR_RUN/a_claim.json" \
  'd["status"]=="package" and d["package_no"]==1 and [s["sample_id"] for s in d["samples"]]==["corr-wake"] and d["token_ids"]==[201]*30+[0,0] and d["padding_count"]==2 and d["wait_ms"]>=700'; then
  ok "等待中的 claim 被更正唤醒，按新序列封包（30x201+2 补齐，wait_ms 反映等待）"
else
  bad "唤醒封包内容/时序不符"
fi

ACK_A=$(post_json "/rounds/$RID_A/packages/1/ack" '{}' "$TMPDIR_RUN/a_ack.json")
[ "$ACK_A" = "200" ] && json_check "$TMPDIR_RUN/a_ack.json" 'd["advanced"] is True' \
  && ok "唤醒包凭原包号 1 确认推进" || bad "ack 失败 $ACK_A"
curl -sS -X POST "$BASE/rounds/$RID_A/finish" >/dev/null
END_A=$(curl -sS -o "$TMPDIR_RUN/a_end.json" -w '%{http_code}' "$BASE/rounds/$RID_A/claim")
[ "$END_A" = "410" ] && ok "收尾 claim -> 410 ended" || bad "收尾状态 $END_A"

# ===========================================================================
echo "==> B. 目标先封包 -> 整批退回（pack_len=8, min_tokens=1）"
RID_B="corr-rollback-${TS}"
CREATE_B=$(post_json /rounds "{\"round_id\":\"$RID_B\",\"pack_len\":8,\"min_tokens\":1,\"claim_wait_seconds\":0.2,\"max_unconfirmed_samples\":10}" "$TMPDIR_RUN/b_create.json")
[ "$CREATE_B" = "200" ] && ok "开轮 $RID_B" || { bad "开轮失败 $CREATE_B"; exit 1; }

SUB_B1=$(post_json "/rounds/$RID_B/samples" \
  '{"sample_id":"corr-sealed","token_ids":[1,2,3,4,5,6,7,8]}' "$TMPDIR_RUN/b_sub1.json")
SUB_B2=$(post_json "/rounds/$RID_B/samples" \
  '{"sample_id":"corr-queued","token_ids":[9,9]}' "$TMPDIR_RUN/b_sub2.json")
{ [ "$SUB_B1" = "200" ] && [ "$SUB_B2" = "200" ]; } && ok "提交 corr-sealed(满长8) 与 corr-queued(长度2)" || bad "提交失败"

# 先领包：满长样本零填充立即封入包 1（corr-queued 留队）。
curl -sS "$BASE/rounds/$RID_B/claim" > "$TMPDIR_RUN/b_claim1.json"
if json_check "$TMPDIR_RUN/b_claim1.json" \
  'd["package_no"]==1 and [s["sample_id"] for s in d["samples"]]==["corr-sealed"] and d["token_ids"]==[1,2,3,4,5,6,7,8]'; then
  ok "corr-sealed 先被封入包 1（原序列 1..8）"
else
  bad "前置封包不符合预期"
fi

# 再发整批更正：一条目标已在包 1，一条目标仍待领。
CORR_B_BODY='{"corrections":[
  {"sample_id":"corr-sealed","old_token_ids":[1,2,3,4,5,6,7,8],"new_token_ids":[8,7,6,5,4,3,2,1]},
  {"sample_id":"corr-queued","old_token_ids":[9,9],"new_token_ids":[99,99,99]}
]}'
CORR_B=$(post_json "/rounds/$RID_B/samples/correct" "$CORR_B_BODY" "$TMPDIR_RUN/b_corr.json")
echo "  更正响应 HTTP $CORR_B："; "$PY" -m json.tool "$TMPDIR_RUN/b_corr.json" | sed 's/^/    /'
if [ "$CORR_B" = "409" ] && json_check "$TMPDIR_RUN/b_corr.json" \
  'd["error"]["code"]=="correction_batch_rejected" and d["error"]["details"]["applied"] is False and len(d["error"]["details"]["failures"])==1 and d["error"]["details"]["failures"][0]["sample_id"]=="corr-sealed" and d["error"]["details"]["failures"][0]["reason"]=="sample_not_queued" and d["error"]["details"]["failures"][0]["package_no"]==1'; then
  ok "整批 409 退回，逐条回报 corr-sealed/sample_not_queued/package_no=1"
else
  bad "整批退回响应不符合契约（HTTP $CORR_B）"
fi

# 查包 / 重领仍是原包体。
curl -sS "$BASE/rounds/$RID_B/packages/1" > "$TMPDIR_RUN/b_pkg1_get.json"
json_check "$TMPDIR_RUN/b_pkg1_get.json" 'd["token_ids"]==[1,2,3,4,5,6,7,8]' \
  && ok "GET /packages/1 返回原包体（未被更正改写）" || bad "查包体被改写"

curl -sS "$BASE/rounds/$RID_B/claim" > "$TMPDIR_RUN/b_replay.json"
json_check "$TMPDIR_RUN/b_replay.json" \
  'd["package_no"]==1 and d["replayed"] is True and d["token_ids"]==[1,2,3,4,5,6,7,8]' \
  && ok "重领返回原包 1（replayed=true，内容一致）" || bad "重领原包异常"

ACK_B=$(post_json "/rounds/$RID_B/packages/1/ack" '{"package_no":1}' "$TMPDIR_RUN/b_ack1.json")
[ "$ACK_B" = "200" ] && json_check "$TMPDIR_RUN/b_ack1.json" 'd["advanced"] is True' \
  && ok "训练端仍凭原包号 1 确认成功" || bad "凭包号 1 确认失败"

# 包 1 释放后再领：corr-queued 封入包 2，且必须是旧序列 [9,9]（新序列未生效）。
curl -sS "$BASE/rounds/$RID_B/claim" > "$TMPDIR_RUN/b_claim2.json"
"$PY" - "$TMPDIR_RUN/b_claim2.json" <<'PY' | sed 's/^/    /'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"package_no={p.get('package_no')} samples={[s['sample_id'] for s in p.get('samples', [])]} token_ids={p.get('token_ids')}")
PY
json_check "$TMPDIR_RUN/b_claim2.json" \
  'd["package_no"]==2 and [s["sample_id"] for s in d["samples"]]==["corr-queued"] and d["token_ids"]==[9,9,0,0,0,0,0,0]' \
  && ok "同批合法条目 corr-queued 未被写入，包 2 仍是旧序列 [9,9]" || bad "整批原子性被破坏"

post_json "/rounds/$RID_B/packages/2/ack" '{"package_no":2}' "$TMPDIR_RUN/b_ack2.json" >/dev/null
curl -sS -X POST "$BASE/rounds/$RID_B/finish" >/dev/null
END_B=$(curl -sS -o "$TMPDIR_RUN/b_end.json" -w '%{http_code}' "$BASE/rounds/$RID_B/claim")
[ "$END_B" = "410" ] && ok "退回轮次收尾 410 ended" || bad "收尾状态 $END_B"

# ===========================================================================
echo "==> C. 旧序列不符：逐条回报 old_sequence_mismatch，整批保持原状"
RID_C="corr-mismatch-${TS}"
post_json /rounds "{\"round_id\":\"$RID_C\",\"pack_len\":16,\"min_tokens\":1,\"claim_wait_seconds\":0.2,\"max_unconfirmed_samples\":8}" "$TMPDIR_RUN/c_create.json" >/dev/null
post_json "/rounds/$RID_C/samples" '{"sample_id":"m1","token_ids":[1,2,3]}' "$TMPDIR_RUN/c_sub1.json" >/dev/null
post_json "/rounds/$RID_C/samples" '{"sample_id":"m2","token_ids":[4,5]}' "$TMPDIR_RUN/c_sub2.json" >/dev/null
CORR_C=$(post_json "/rounds/$RID_C/samples/correct" '{
  "corrections":[
    {"sample_id":"m1","old_token_ids":[9,9,9],"new_token_ids":[7,7]},
    {"sample_id":"m2","old_token_ids":[4,5],"new_token_ids":[40,50,51]}
  ]}' "$TMPDIR_RUN/c_corr.json")
[ "$CORR_C" = "409" ] && json_check "$TMPDIR_RUN/c_corr.json" \
  'd["error"]["details"]["failures"][0]["reason"]=="old_sequence_mismatch" and d["error"]["details"]["failures"][0]["current_token_ids"]==[1,2,3]' \
  && ok "旧序列不符返回 409 并携带当前序列" || bad "旧序列不符回报异常（HTTP $CORR_C）"
curl -sS "$BASE/rounds/$RID_C/claim" > "$TMPDIR_RUN/c_claim.json"
json_check "$TMPDIR_RUN/c_claim.json" 'd["token_ids"][:5]==[1,2,3,4,5]' \
  && ok "整批退回后 m1/m2 仍按原始序列封包" || bad "旧序列不符批次发生了部分写入"
post_json "/rounds/$RID_C/packages/1/ack" '{"package_no":1}' "$TMPDIR_RUN/c_ack.json" >/dev/null
curl -sS -X POST "$BASE/rounds/$RID_C/finish" >/dev/null
curl -sS "$BASE/rounds/$RID_C/claim" >/dev/null

echo
echo "=============================================================================="
echo "更正走查结果：✅ $PASS 项通过，❌ $FAIL 项失败"
echo "交互式文档：$BASE/docs （samples 分组下 POST /rounds/{round_id}/samples/correct）"
echo "=============================================================================="
[ "$FAIL" -eq 0 ]
