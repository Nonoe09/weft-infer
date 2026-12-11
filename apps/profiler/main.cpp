#include "weft_commands.hpp"

int main(int argc, char** argv) {
    return weft::cmd_profile(argc, argv, /*default_stdout_for_legacy=*/true);
}
