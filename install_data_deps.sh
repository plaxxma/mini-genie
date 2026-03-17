#!/bin/bash
# 데이터 생성에 필요한 패키지 설치 (Lightning AI 시스템 환경)
# 실행: ./install_data_deps.sh

echo "🔧 Installing data generation dependencies..."
echo "🖥️  Environment: Lightning AI System Python"
echo ""

# 패키지 설치
echo "Installing gym..."
pip install gym==0.26.2 -q

echo "Installing procgen..."
pip install procgen -q

echo "Installing opencv-python..."
pip install opencv-python -q

echo ""
echo "✅ Installation complete!"
echo ""
echo "🧪 Testing imports..."
python -c "import gym; import procgen; import cv2; print('✅ All packages OK')"

echo ""
echo "🚀 Ready to generate data! Run:"
echo "   chmod +x parallel_generate.sh"
echo "   ./parallel_generate.sh"
