#include <torch/script.h> // TorchScript 헤더
#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <memory>
#include <unordered_map>
#include "circularBuffer.h"

// StatePredictor 클래스 정의
class StatePredictor {
public:
    StatePredictor(int seq_len);
    ~StatePredictor();

    int initialize(const char* weight_path = "lstm_tracker.pt");

    void predict(int track_id, const float* state, float* output);

private:
    torch::jit::script::Module module_;
    c10::IValue lstm_state_; // LSTM 상태(히든/셀)
    bool initialized_;
    int seq_len_;

    // track_id별 CircularBuffer 관리
    std::unordered_map<int, CircularBuffer> circularBufferMap;
    static constexpr int buffer_size_ = 10; // 시퀀스 길이
};

StatePredictor::StatePredictor(int seq_len)
    : initialized_(false), seq_len_(seq_len){
    initialize("lstm_tracker.pt");
    lstm_state_ = c10::IValue(); // 초기 상태
}

StatePredictor::~StatePredictor() {
    // 필요시 소멸자에서 자원 해제
}

int StatePredictor::initialize(const char* weight_path) {
    if (initialized_) {
        return 0; // 이미 초기화됨
    }
    try {
        module_ = torch::jit::load("lstm_tracker.pt");
        initialized_ = true;
        std::cout << "[StatePredictor::initialize] Load Model : " << weight_path << std::endl;
        return 0;
    } 
    catch (const c10::Error& e) {
        std::cerr << "[StatePredictor::initialize] Error Loading Model : " << e.what() << std::endl;
        initialized_ = false;
        return -1;
    }
}

void StatePredictor::predict(int track_id, const float* state, float* output) {
    if (!initialized_) {
        std::cerr << "모델이 초기화되지 않았습니다." << std::endl;
        return; 
    }

    // track_id에 해당하는 CircularBuffer가 없으면 생성
    if (circularBufferMap.find(track_id) == circularBufferMap.end()) {
        circularBufferMap.emplace(track_id, CircularBuffer(seq_len_));

        std::cout << "map created for track_id : " << track_id << std::endl;    // test
    }
    std::cout << "[track_id] : " << track_id << " =============================================" << std::endl;    // test
    // 입력 state(float[6])를 StateVector로 변환
    StateVector sv;
    std::memcpy(sv.state, state, sizeof(float) * 6);

    // 해당 track_id의 CircularBuffer에 state 추가
    circularBufferMap[track_id].put(sv);

    // 시퀀스 가져오기
    std::vector<StateVector> sequence(seq_len_);
    circularBufferMap[track_id].getOrdered(sequence.data(), seq_len_);

    // StateVector 배열을 float 배열로 변환
    std::vector<float> flat_sequence;
    for (const auto& s : sequence) {
        flat_sequence.insert(flat_sequence.end(), s.state, s.state + 6);

        std::cout << "s.state : ";          // test
        for (int i = 0; i < 6; ++i) {       // test
            std::cout << s.state[i] << " "; // test
        }                                   // test
        std::cout << std::endl;             // test
    }

    int num_states = static_cast<int>(sequence.size());

    std::cout << "num_states : " << num_states << std::endl;    // test

    try {
        torch::Tensor input_tensor = torch::from_blob(flat_sequence.data(),
                                                      {1, num_states, 6},
                                                      torch::kFloat32).clone();

        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input_tensor);

        at::Tensor output_tensor = module_.forward(inputs).toTensor();

        // 출력 shape이 (1, 1, 6) 인 경우
        if (output_tensor.sizes().size() == 3 && output_tensor.size(0) == 1 && output_tensor.size(1) == 1 && output_tensor.size(2) == 6) {
            std::memcpy(output, output_tensor[0][0].data_ptr<float>(), sizeof(float) * 6);
        }
        // 출력 shape이 (1, 6) 인 경우
        else if (output_tensor.sizes().size() == 2 && output_tensor.size(0) == 1 && output_tensor.size(1) == 6) {
            std::memcpy(output, output_tensor[0].data_ptr<float>(), sizeof(float) * 6);
        }
        // 출력 shape이 (6,) 인 경우
        else if (output_tensor.sizes().size() == 1 && output_tensor.size(0) == 6) {
            std::memcpy(output, output_tensor.data_ptr<float>(), sizeof(float) * 6);
        }
        // 그 외의 경우
        else {
            std::cerr << "예상치 못한 출력 shape: " << output_tensor.sizes() << std::endl;
        }
    }
    catch (const c10::Error& e) {
        std::cerr << "모델 실행 오류: " << e.what() << std::endl;
    }
}

int main() {
    
    StatePredictor predictor(10);
    
    float output[6];

    // 30개의 테스트 벡터를 순차적으로 생성하여 예측
    for (int t = 0; t < 30; ++t) {
        float test_state[6];
        
        for (int id = 0; id < 3; ++id) { // 3개의 트랙 ID 사용
            int track_id = id;
            // 예시: 각 원소에 t와 id를 더해가며 값 생성 (원하는 패턴으로 수정 가능)
            for (int i = 0; i < 6; ++i) {
                test_state[i] = static_cast<float>(t + i + id * 10);
            }
            predictor.predict(track_id, test_state, output);
            std::cout << "Track ID " << track_id << ", Input state " << t << ": ";
            for (int i = 0; i < 6; ++i) {
                std::cout << test_state[i] << " ";
            }
            std::cout << "\nPredicted next state : ";
            for (int i = 0; i < 6; ++i) {
                std::cout << output[i] << " ";
            }
            std::cout << std::endl << std::endl;
		}
    }
    return 0;
}

// C 인터페이스로 내보내기
extern "C" {
    __declspec(dllexport) void* create_state_predictor(int seq_len) {
        return new StatePredictor(seq_len);
    }
    __declspec(dllexport) void destroy_state_predictor(void* handle) {
        delete static_cast<StatePredictor*>(handle);
    }
    __declspec(dllexport) void run_state_prediction(void* handle, int track_id, const float* state, float* output) {
        static_cast<StatePredictor*>(handle)->predict(track_id, state, output);
    }
}
