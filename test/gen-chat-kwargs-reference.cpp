#include "chat.h"

#include <iostream>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    const std::string source =
        "{{ preserve_thinking }}|{{ clear_thinking }}|"
        "{{ truncate_history_thinking }}|{{ drop_thinking }}|"
        "{{ reasoning_effort }}|{{ reasoning_strength }}";
    auto templates = common_chat_templates_init(nullptr, source);
    common_chat_templates_inputs inputs;
    inputs.add_generation_prompt = false;
    inputs.chat_template_kwargs["preserve_reasoning"] = argv[1];
    inputs.chat_template_kwargs["reasoning_effort"] = argv[2];
    if (std::string(argv[3]) == "explicit") {
        inputs.chat_template_kwargs["preserve_thinking"] = "true";
        inputs.chat_template_kwargs["clear_thinking"] = "false";
        inputs.chat_template_kwargs["truncate_history_thinking"] = "false";
        inputs.chat_template_kwargs["drop_thinking"] = "false";
        inputs.chat_template_kwargs["reasoning_strength"] = "\"custom\"";
    }
    std::cout << common_chat_templates_apply(templates.get(), inputs).prompt.str();
}
