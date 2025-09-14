#pragma once
#include <vector>
#include <cstring>

struct StateVector {
    float state[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }; // x, y, z, vx, vy, vz
};

class CircularBuffer {
private:
	std::vector<StateVector> buffer;    // Circular buffer 저장소
    int max_size;                       // Circular buffer 저장소 크기
    int current_idx;                    // 새로 덮어쓸 현재 인덱스

public:
    CircularBuffer();
    explicit CircularBuffer(int max_size);
    void put(const StateVector& data);
    void getOrdered(StateVector* outBuf, int count) const;
};