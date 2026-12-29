// Calls the b13726 server's exported Anthropic request converter for fixtures.
#include "server-chat.h"

#include <iostream>
#include <string>

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            std::cout << server_chat_convert_anthropic_to_oai(json::parse(line)).dump() << '\n';
        } catch (const std::exception & error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
