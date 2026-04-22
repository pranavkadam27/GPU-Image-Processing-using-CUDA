NVCC     := nvcc -ccbin g++
FLAGS    := -std=c++17
LIBS     := -ltiff

TARGET   := bin/converter
SRC      := src/main.cu

.PHONY: all clean setup

all: setup $(TARGET)

setup:
	mkdir -p bin

$(TARGET): $(SRC)
	$(NVCC) $(FLAGS) $< -o $@ $(LIBS)

clean:
	rm -f $(TARGET)
