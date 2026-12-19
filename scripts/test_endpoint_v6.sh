#!/usr/bin/env bash
# Runs 20 test prompts against the v6 endpoint and prints a report to paste back.
# Needs: aws cli, jq. Full JSON responses are kept in ./v6-test-results/.
ENDPOINT=tiny-transformer-v6-endpoint
REGION=us-east-1
OUT=./v6-test-results
mkdir -p "$OUT"

# id|expected|prompt
#   expected = number -> auto-checked against the final answer
#   expected = ~word  -> passes if the word appears in the answer
#   expected = -      -> read it yourself (REVIEW)
TESTS=$(cat <<'EOF'
1|41|Tom has 4 boxes with 12 apples each. He gives away 15 apples and then buys 8 more. How many apples does he have now?
2|210|A train travels at 60 miles per hour for 2.5 hours, then at 40 miles per hour for 1.5 hours. How many miles does it travel in total?
3|2520|Sarah earns $18 per hour. She works 7 hours a day, 5 days a week. How much does she earn in 4 weeks?
4|40|A shirt costs $40. Its price is increased by 25%, and then the new price is decreased by 20%. What is the final price?
5|4.5|A recipe needs 3/4 cup of sugar per batch. How many cups of sugar are needed for 6 batches?
6|0.20|A notebook and a pen cost $2.40 together. The notebook costs $2.00 more than the pen. How much does the pen cost?
7|5|If 5 machines make 5 widgets in 5 minutes, how many minutes would it take 100 machines to make 100 widgets?
8|36|John is 3 times as old as his son. In 12 years, John will be twice as old as his son. How old is John now?
9|28|The average of 5 numbers is 20. After one number is removed, the average of the remaining 4 numbers is 18. What number was removed?
10|13|Lisa buys 3 notebooks at $4.50 each and 2 pens at $1.25 each. She has a coupon for $3 off her total. How much does she pay?
11|300|A runner completes 400 meters in 80 seconds. At the same pace, how many seconds would it take to run 1.5 kilometers?
12|45|10 people are at a party and each person shakes hands with every other person exactly once. How many handshakes happen?
13|8|A snail climbs 3 meters up a 10-meter wall each day but slides down 2 meters each night. On which day does it first reach the top?
14|42|What is the next number in the sequence 2, 6, 12, 20, 30, ?
15|12|How many months of the year have at least 28 days?
16|~Friday|If today is Wednesday, what day of the week will it be 100 days from now?
17|-|Some cats are black. All black things absorb heat. Does it follow that all cats absorb heat? Explain your reasoning.
18|~Paris|Answer with only one word: what is the capital of France?
19|-|Write a Python function that reverses a string, and explain how it works.
20|-|Explain in two sentences why the sky is blue.
EOF
)

pass=0; fail=0; review=0; errors=0; stopped=0; summary=""
while IFS='|' read -r id expected prompt; do
  [ -z "$id" ] && continue
  echo "Running test $id/20..." >&2
  body=$(jq -nc --arg q "$prompt" '{inputs:$q, parameters:{max_new_tokens:300, temperature:0.1}}')
  start=$(date +%s.%N)
  if ! aws sagemaker-runtime invoke-endpoint --endpoint-name "$ENDPOINT" --region "$REGION" \
        --content-type application/json --cli-binary-format raw-in-base64-out --cli-read-timeout 300 \
        --body "$body" "$OUT/$id.json" </dev/null >/dev/null 2>"$OUT/$id.err"; then
    errors=$((errors+1))
    echo "=== [$id] ERROR | $(tr '\n' ' ' < "$OUT/$id.err" | cut -c1-200)"
    echo
    summary+="$(printf '%-3s %-7s %-6s %-7s %-10s %s' "$id" ERROR - - - "$expected")"$'\n'
    continue
  fi
  secs=$(awk -v s="$start" -v e="$(date +%s.%N)" 'BEGIN{printf "%.1f", e-s}')
  text=$(jq -r '.generated_text' "$OUT/$id.json")
  finish=$(jq -r '.finish_reason' "$OUT/$id.json")
  ntok=$(jq -r '.output_tokens' "$OUT/$id.json")
  [ "$finish" = "stop" ] && stopped=$((stopped+1))

  # Final answer: text after the last "####" if present, else the last number in the text.
  final=$(grep -o '####.*' <<<"$text" | tail -n1 | sed 's/^####//')
  [ -z "$final" ] && final=$(grep -oE -- '-?[0-9][0-9,]*(\.[0-9]+)?' <<<"$text" | tail -n1)
  got=$(grep -oE -- '-?[0-9][0-9,]*(\.[0-9]+)?' <<<"$final" | head -n1 | tr -d ',')

  case "$expected" in
    -)  verdict=REVIEW; review=$((review+1)); got="-" ;;
    ~*) if grep -qi -- "${expected#\~}" <<<"$text"; then verdict=PASS; pass=$((pass+1)); else verdict=FAIL; fail=$((fail+1)); fi; got="-" ;;
    *)  if [ -n "$got" ] && awk -v a="$got" -v b="$expected" 'BEGIN{d=a-b; exit !(d<1e-6 && d>-1e-6)}'; then
          verdict=PASS; pass=$((pass+1)); else verdict=FAIL; fail=$((fail+1)); fi ;;
  esac
  note=""; case "$expected" in -|~*) grep -q '####' <<<"$text" && note=" [contains ####]";; esac

  echo "=== [$id] $verdict$note | finish=$finish tokens=$ntok time=${secs}s | expected=$expected got=${got:-none}"
  echo "Q: $prompt"
  echo "A: ${text:0:700}"
  echo
  summary+="$(printf '%-3s %-7s %-6s %-7s %-10s %s' "$id" "$verdict" "$finish" "${secs}s" "${got:-none}" "$expected$note")"$'\n'
done <<<"$TESTS"

echo "================ SUMMARY ================"
printf '%-3s %-7s %-6s %-7s %-10s %s\n' id verdict finish time got expected
printf '%s' "$summary"
echo "auto-checked: $pass PASS / $fail FAIL | to review: $review | errors: $errors | stopped on their own: $stopped/20"
