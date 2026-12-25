#include <acl/acl.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char *kModelInputs[] = {"input_ids", "attention_mask", "token_type_ids"};
constexpr const char *kModelOutputs[] = {"intent_logits", "slot_logits"};
constexpr size_t kExpectedInputs = 3;
constexpr size_t kExpectedOutputs = 2;
constexpr size_t kInputBytes = 1 * 192 * sizeof(int64_t);
constexpr size_t kIntentBytes = 1 * 11 * sizeof(float);
constexpr size_t kSlotBytes = 1 * 192 * 41 * sizeof(float);

struct AclState {
    bool initialized = false;
    int32_t device_id = 0;
    bool device_set = false;
    aclrtContext context = nullptr;
    bool context_created = false;
    uint32_t model_id = 0;
    bool model_loaded = false;
    aclmdlDesc *desc = nullptr;
    aclmdlDataset *input_dataset = nullptr;
    aclmdlDataset *output_dataset = nullptr;
    std::vector<void *> device_buffers;
    std::vector<aclDataBuffer *> data_buffers;

    ~AclState() {
        if (input_dataset != nullptr) {
            aclmdlDestroyDataset(input_dataset);
        }
        if (output_dataset != nullptr) {
            aclmdlDestroyDataset(output_dataset);
        }
        for (aclDataBuffer *buffer : data_buffers) {
            if (buffer != nullptr) {
                aclDestroyDataBuffer(buffer);
            }
        }
        for (void *pointer : device_buffers) {
            if (pointer != nullptr) {
                aclrtFree(pointer);
            }
        }
        if (desc != nullptr) {
            aclmdlDestroyDesc(desc);
        }
        if (model_loaded) {
            aclmdlUnload(model_id);
        }
        if (context_created) {
            aclrtDestroyContext(context);
        }
        if (device_set) {
            aclrtResetDevice(device_id);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

std::vector<uint8_t> read_binary_file(const std::string &path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open file for reading: " + path);
    }
    const std::streamsize size = stream.tellg();
    if (size <= 0) {
        throw std::runtime_error("empty or unreadable file: " + path);
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    stream.seekg(0, std::ios::beg);
    if (!stream.read(reinterpret_cast<char *>(bytes.data()), size)) {
        throw std::runtime_error("short read from file: " + path);
    }
    return bytes;
}

void write_binary_file(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open file for writing: " + path);
    }
    stream.write(reinterpret_cast<const char *>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    if (!stream) {
        throw std::runtime_error("short write to file: " + path);
    }
}

void check_acl(aclError error, const char *expression) {
    if (error == ACL_SUCCESS) {
        return;
    }
    const char *message = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(expression) + " failed with ACL error " +
                             std::to_string(static_cast<int>(error)) + ": " +
                             (message == nullptr ? "no message" : message));
}

#define ACL_CHECK(expression) check_acl((expression), #expression)

const char *canonical_expected_name(const char *name,
                                    const char *const *expected,
                                    size_t expected_count) {
    if (name == nullptr) {
        return nullptr;
    }
    const std::string actual(name);
    for (size_t index = 0; index < expected_count; ++index) {
        const std::string expected_name(expected[index]);
        if (actual == expected_name ||
            (actual.size() > expected_name.size() + 1U &&
             actual.compare(actual.size() - expected_name.size(),
                            expected_name.size(),
                            expected_name) == 0 &&
             (actual[actual.size() - expected_name.size() - 1U] == ':' ||
              actual[actual.size() - expected_name.size() - 1U] == '/'))) {
            return expected[index];
        }
    }
    return nullptr;
}

std::string join_path(const std::string &directory, const std::string &filename) {
    if (!directory.empty() && directory.back() == '/') {
        return directory + filename;
    }
    return directory + "/" + filename;
}

void add_device_buffer(AclState &state,
                       aclmdlDataset *dataset,
                       const std::vector<uint8_t> &host_bytes) {
    void *device_pointer = nullptr;
    ACL_CHECK(aclrtMalloc(&device_pointer,
                          host_bytes.size(),
                          ACL_MEM_MALLOC_HUGE_FIRST));
    state.device_buffers.push_back(device_pointer);
    ACL_CHECK(aclrtMemcpy(device_pointer,
                          host_bytes.size(),
                          host_bytes.data(),
                          host_bytes.size(),
                          ACL_MEMCPY_HOST_TO_DEVICE));
    aclDataBuffer *buffer = aclCreateDataBuffer(device_pointer, host_bytes.size());
    if (buffer == nullptr) {
        throw std::runtime_error("aclCreateDataBuffer returned null for input");
    }
    state.data_buffers.push_back(buffer);
    ACL_CHECK(aclmdlAddDatasetBuffer(dataset, buffer));
}

void add_output_buffer(AclState &state,
                       aclmdlDataset *dataset,
                       size_t size_bytes) {
    void *device_pointer = nullptr;
    ACL_CHECK(aclrtMalloc(&device_pointer, size_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    state.device_buffers.push_back(device_pointer);
    aclDataBuffer *buffer = aclCreateDataBuffer(device_pointer, size_bytes);
    if (buffer == nullptr) {
        throw std::runtime_error("aclCreateDataBuffer returned null for output");
    }
    state.data_buffers.push_back(buffer);
    ACL_CHECK(aclmdlAddDatasetBuffer(dataset, buffer));
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: " << argv[0]
                  << " <model.om> <input_dir> <output_dir>\n";
        return 2;
    }

    const std::string model_path = argv[1];
    const std::string input_dir = argv[2];
    const std::string output_dir = argv[3];
    AclState state;

    try {
        ACL_CHECK(aclInit(nullptr));
        state.initialized = true;
        ACL_CHECK(aclrtSetDevice(state.device_id));
        state.device_set = true;
        ACL_CHECK(aclrtCreateContext(&state.context, state.device_id));
        state.context_created = true;
        ACL_CHECK(aclrtSetCurrentContext(state.context));

        ACL_CHECK(aclmdlLoadFromFile(model_path.c_str(), &state.model_id));
        state.model_loaded = true;
        state.desc = aclmdlCreateDesc();
        if (state.desc == nullptr) {
            throw std::runtime_error("aclmdlCreateDesc returned null");
        }
        ACL_CHECK(aclmdlGetDesc(state.desc, state.model_id));

        const size_t input_count = aclmdlGetNumInputs(state.desc);
        const size_t output_count = aclmdlGetNumOutputs(state.desc);
        if (input_count != kExpectedInputs || output_count != kExpectedOutputs) {
            throw std::runtime_error(
                "unexpected model I/O count: inputs=" + std::to_string(input_count) +
                " outputs=" + std::to_string(output_count));
        }

        state.input_dataset = aclmdlCreateDataset();
        state.output_dataset = aclmdlCreateDataset();
        if (state.input_dataset == nullptr || state.output_dataset == nullptr) {
            throw std::runtime_error("aclmdlCreateDataset returned null");
        }

        for (size_t index = 0; index < input_count; ++index) {
            const char *raw_name = aclmdlGetInputNameByIndex(state.desc, index);
            const char *name =
                canonical_expected_name(raw_name, kModelInputs, kExpectedInputs);
            if (name == nullptr) {
                throw std::runtime_error("unexpected input name at index " +
                                         std::to_string(index) + ": " +
                                         (raw_name == nullptr ? "<null>" : raw_name));
            }
            const size_t size_bytes = aclmdlGetInputSizeByIndex(state.desc, index);
            if (size_bytes != kInputBytes) {
                throw std::runtime_error(
                    "unexpected input size for " + std::string(name) + ": " +
                    std::to_string(size_bytes));
            }
            const std::string path = join_path(input_dir, std::string(name) + ".bin");
            const std::vector<uint8_t> host_bytes = read_binary_file(path);
            if (host_bytes.size() != size_bytes) {
                throw std::runtime_error("raw input size mismatch for " + std::string(name) +
                                         ": file=" + std::to_string(host_bytes.size()) +
                                         " model=" + std::to_string(size_bytes));
            }
            add_device_buffer(state, state.input_dataset, host_bytes);
            std::cout << "INPUT index=" << index << " name=" << name
                      << " raw_name=" << raw_name << " bytes=" << size_bytes << "\n";
        }

        for (size_t index = 0; index < output_count; ++index) {
            const char *raw_name = aclmdlGetOutputNameByIndex(state.desc, index);
            const char *name =
                canonical_expected_name(raw_name, kModelOutputs, kExpectedOutputs);
            if (name == nullptr) {
                throw std::runtime_error("unexpected output name at index " +
                                         std::to_string(index) + ": " +
                                         (raw_name == nullptr ? "<null>" : raw_name));
            }
            const size_t size_bytes = aclmdlGetOutputSizeByIndex(state.desc, index);
            const std::string output_name(name);
            const size_t expected_bytes =
                output_name == "intent_logits" ? kIntentBytes : kSlotBytes;
            if (size_bytes != expected_bytes) {
                throw std::runtime_error(
                    "unexpected output size for " + output_name + ": " +
                    std::to_string(size_bytes) + " expected=" +
                    std::to_string(expected_bytes));
            }
            add_output_buffer(state, state.output_dataset, size_bytes);
            std::cout << "OUTPUT index=" << index << " name=" << name
                      << " raw_name=" << raw_name << " bytes=" << size_bytes << "\n";
        }

        ACL_CHECK(aclmdlExecute(state.model_id, state.input_dataset, state.output_dataset));
        ACL_CHECK(aclrtSynchronizeDevice());

        for (size_t index = 0; index < output_count; ++index) {
            aclDataBuffer *buffer =
                aclmdlGetDatasetBuffer(state.output_dataset, index);
            if (buffer == nullptr) {
                throw std::runtime_error("missing output dataset buffer at index " +
                                         std::to_string(index));
            }
            void *device_pointer = aclGetDataBufferAddr(buffer);
            const size_t size_bytes = aclGetDataBufferSizeV2(buffer);
            std::vector<uint8_t> host_bytes(size_bytes);
            ACL_CHECK(aclrtMemcpy(host_bytes.data(),
                                  host_bytes.size(),
                                  device_pointer,
                                  size_bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST));
            const char *raw_name = aclmdlGetOutputNameByIndex(state.desc, index);
            const char *name =
                canonical_expected_name(raw_name, kModelOutputs, kExpectedOutputs);
            if (name == nullptr) {
                throw std::runtime_error("cannot canonicalize output name at index " +
                                         std::to_string(index));
            }
            const std::string output_path =
                join_path(output_dir, std::string(name) + ".bin");
            write_binary_file(output_path, host_bytes);
            std::cout << "WROTE name=" << name << " path=" << output_path
                      << " bytes=" << size_bytes << "\n";
        }
        std::cout << "ASCENDCL_SMOKE_OK\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ASCENDCL_SMOKE_FAILED: " << error.what() << "\n";
        return 1;
    }
}
