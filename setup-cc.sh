#!/bin/bash

set -e

API_KEY="sk-VYWQZKAWSFWUPRP20251223236DWL5HW9P2"
if [ -z "$API_KEY" ] || [ "$API_KEY" = "__API_KEY__" ]; then
  echo "ERROR: API Key not set"
  exit 1
fi

CLAUDE_DIR="$HOME/.claude"
mkdir -p "$CLAUDE_DIR"

cat > "$CLAUDE_DIR/settings.json" << EOF
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://xiaoheiziai.tiantianyy.com",
    "ANTHROPIC_AUTH_TOKEN": "$API_KEY"
  }
}
EOF

cat > "$CLAUDE_DIR/config.json" << 'EOF'
{
  "primaryApiKey": "any"
}
EOF

chmod 600 "$CLAUDE_DIR/settings.json" "$CLAUDE_DIR/config.json" || true

echo "✅ 配置完成！文件已写入: $CLAUDE_DIR"
echo "请重启 Claude Code 使配置生效"
