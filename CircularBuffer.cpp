#include "CircularBuffer.h"

CircularBuffer::CircularBuffer()
    : max_size(1), current_idx(0), buffer(1) // 기본값으로 초기화
{
}

CircularBuffer::CircularBuffer(int max_size)
    : buffer(max_size), max_size(max_size), current_idx(0) {}

void CircularBuffer::put(const StateVector& data) {
    buffer[current_idx] = data;
    current_idx = (current_idx + 1) % max_size;
}

//					       current_idx
//                              v
// +---------------------------------------------------+
// |                            |       firstPart      |
// +---------------------------------------------------+
void CircularBuffer::getOrdered(StateVector* outBuf, int count) const {
	// 요청 크기 제한
    if (count > max_size)
        count = max_size;

    // current_idx부터 끝까지 복사
    int firstPart = max_size - current_idx;
    if (count <= firstPart) {
        std::memcpy(outBuf, &buffer[current_idx], sizeof(StateVector) * count);
    } else {
        std::memcpy(outBuf, &buffer[current_idx], sizeof(StateVector) * firstPart);
        std::memcpy(outBuf + firstPart, &buffer[0], sizeof(StateVector) * (count - firstPart));
    }
}