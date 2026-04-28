#!/bin/bash

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 RAG Q&A System - Quick Start${NC}\n"

# 1. Create folders
echo "Creating folders..."
mkdir -p data/{raw,processed}

# 2. Copy .env
if [ ! -f .env ]; then
    echo "Creating .env file..."
    cp .env.example .env
    echo -e "${GREEN}✅ Created .env - edit with your OpenAI key${NC}"
fi

# 3. Install dependencies
echo -e "\n${BLUE}Installing dependencies...${NC}"
pip install -r requirements.txt

# 4. Instructions
echo -e "\n${GREEN}✅ Setup complete!${NC}\n"
echo -e "${BLUE}Next steps:${NC}"
echo "1. Place PDFs in: data/raw/"
echo "2. Edit .env with your OpenAI API key"
echo "3. Run: streamlit run app.py"
echo "   OR: python cli.py --setup && python cli.py"