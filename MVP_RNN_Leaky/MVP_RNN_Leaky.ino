// MVP base RNN async leaky activation //

#include "em_cmu.h"
#include "em_gpio.h"
#include "dmadrv.h"
#include "em_prs.h"
#include "em_timer.h"
#include "em_vdac.h"
#include "sl_math_mvp.h"
#include "sl_se_manager.h"
#include "sl_se_manager_entropy.h"

#define SAMPLE_RATE 44100
#define BLOCK_SIZE  128
#define N_NEURONS   128
#define PRS_CH_TIMER 0
#define AUG_SIZE    (N_NEURONS + 2)

uint16_t dacBufL[2][BLOCK_SIZE];
uint16_t dacBufR[2][BLOCK_SIZE];

LDMA_Descriptor_t descL[2];
LDMA_Descriptor_t descR[2];

unsigned int dmaChL = 0;
unsigned int dmaChR = 0;

volatile uint8_t readyBufIdx = 0;
volatile bool needNextBlock = false;

alignas(4) float16_t W_aug_data[N_NEURONS * AUG_SIZE];
alignas(4) float16_t h_aug_data[AUG_SIZE];
alignas(4) float16_t z_data[N_NEURONS];

alignas(4) float16_t alpha[N_NEURONS];
alignas(4) float16_t one_minus_alpha[N_NEURONS];
alignas(4) float16_t h_new[N_NEURONS];
alignas(4) float16_t h_old_scaled[N_NEURONS];

alignas(4) float16_t act_x2[N_NEURONS];
alignas(4) float16_t act_x3[N_NEURONS];

sl_math_matrix_f16_t matW_aug, matH_aug, matZ;

static uint32_t rngState = 0x12345678u;

static void init_hardware_entropy(void) {

  sl_se_command_context_t cmd_ctx;
  uint32_t trng_seed = 0;

  sl_se_init();
  sl_se_init_command_context(&cmd_ctx);

  if (sl_se_get_random(&cmd_ctx, &trng_seed, sizeof(trng_seed)) == SL_STATUS_OK && trng_seed != 0) {
    rngState = trng_seed;
  } else {
    rngState ^= DWT->CYCCNT;
  }

}

static inline uint32_t xorshift32(void) {

  uint32_t x = rngState;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  rngState = x;
  return x;

}

static inline float frand(void) {

  return ((float)(xorshift32() & 0xFFFF) / 32768.0f) - 1.0f;

}

static inline float grand(void) {

  return (frand() + frand() + frand() + frand()) * 0.5f;

}

static void scale_spectral_radius_aug(float targetRadius) {

  static float v[N_NEURONS];
  static float Wf[N_NEURONS * N_NEURONS];

  for (int r = 0; r < N_NEURONS; r++) {
    for (int c = 0; c < N_NEURONS; c++) {
      Wf[r * N_NEURONS + c] = (float)W_aug_data[r * AUG_SIZE + c];
    }
    v[r] = grand();
  }

  float lambda = 0.0f;
  for (int iter = 0; iter < 50; iter++) {
    float w[N_NEURONS];
    float norm = 0.0f;
    for (int i = 0; i < N_NEURONS; i++) {
      float s = 0.0f;
      for (int j = 0; j < N_NEURONS; j++) s += Wf[i * N_NEURONS + j] * v[j];
      w[i] = s;
      norm += s * s;
    }
    norm = sqrtf(norm);
    if (norm < 1e-6f) {
      lambda = 0.0f;
      break;
    }
    lambda = norm;
    for (int i = 0; i < N_NEURONS; i++) v[i] = w[i] / norm;
  }

  if (lambda > 1e-6f) {
    float scale = targetRadius / lambda;
    for (int r = 0; r < N_NEURONS; r++) {
      for (int c = 0; c < N_NEURONS; c++) {
        W_aug_data[r * AUG_SIZE + c] = (float16_t)(Wf[r * N_NEURONS + c] * scale);
      }
    }
  }

}

void setupMVP_RNN() {

  const float sparsity = 0.15f;

  for (int r = 0; r < N_NEURONS; r++) {
    for (int c = 0; c < N_NEURONS; c++) {
      if (r == c) {
        W_aug_data[r * AUG_SIZE + c] = (float16_t)(grand() * 0.07f - 0.04f);
        continue;
      }
      float prob = (float)(xorshift32() & 0xFFFF) / 65536.0f;
      if (prob < sparsity) {
        float w = grand() * 0.9f;
        W_aug_data[r * AUG_SIZE + c] = (float16_t)w;
      } else {
        W_aug_data[r * AUG_SIZE + c] = (float16_t)0.0f;
      }
    }
    W_aug_data[r * AUG_SIZE + N_NEURONS] = (float16_t)(grand() * 0.45f);
    W_aug_data[r * AUG_SIZE + N_NEURONS + 1] = (float16_t)(grand() * 0.01f);
    h_aug_data[r] = (float16_t)(grand() * 0.1f);
  }

  const float min_alpha = 0.005f;
  for (int i = 0; i < N_NEURONS; i++) {
    float rand_norm = (float)(xorshift32() & 0xFFFF) / 65536.0f;
    float a = powf(min_alpha, rand_norm);
    alpha[i] = (float16_t)a;
    one_minus_alpha[i] = (float16_t)(1.0f - a);
  }

  scale_spectral_radius_aug(1.25f);

  h_aug_data[N_NEURONS]     = (float16_t)0.0f;
  h_aug_data[N_NEURONS + 1] = (float16_t)1.0f;

  sl_math_matrix_init_f16(&matW_aug, N_NEURONS, AUG_SIZE, W_aug_data);
  sl_math_matrix_init_f16(&matH_aug, AUG_SIZE, 1, h_aug_data);
  sl_math_matrix_init_f16(&matZ, N_NEURONS, 1, z_data);

}

static inline void activation_leaky_mvp(void) {

  const float16_t amount = (float16_t)0.25f;

  sl_math_mvp_vector_mult_f16(z_data, z_data, act_x2, N_NEURONS);
  sl_math_mvp_vector_mult_f16(act_x2, z_data, act_x3, N_NEURONS);
  sl_math_mvp_vector_scale_f16(act_x3, amount, act_x2, N_NEURONS);
  sl_math_mvp_vector_sub_f16(z_data, act_x2, h_new, N_NEURONS);

  sl_math_mvp_vector_clip_f16(h_new, h_new, (float16_t)-1.0f, (float16_t)1.0f, N_NEURONS);

  sl_math_mvp_vector_mult_f16(h_new, alpha, h_new, N_NEURONS);
  sl_math_mvp_vector_mult_f16(h_aug_data, one_minus_alpha, h_old_scaled, N_NEURONS);
  sl_math_mvp_vector_add_f16(h_new, h_old_scaled, h_aug_data, N_NEURONS);

}

static inline void rnn_step_mvp(void) {

  h_aug_data[N_NEURONS] = h_aug_data[N_NEURONS-1] * (float16_t)-0.05f;
  
  sl_math_mvp_matrix_mult_f16(&matW_aug, &matH_aug, &matZ);
  activation_leaky_mvp();

}

void renderBlockMVP(uint8_t bufIdx) {

  static float dcStateL = 0.0f;
  static float dcStateR = 0.0f;

  for (int i = 0; i < BLOCK_SIZE; i++) {

    rnn_step_mvp();

    float yL = (float)h_aug_data[0]; 
    float yR = (float)h_aug_data[N_NEURONS/2];

    dcStateL += 0.001f * (yL - dcStateL);
    dcStateR += 0.001f * (yR - dcStateR);

    float outL = yL - dcStateL;
    float outR = yR - dcStateR;

    if (outL >  1.0f) outL =  1.0f;
    if (outL < -1.0f) outL = -1.0f;
    if (outR >  1.0f) outR =  1.0f;
    if (outR < -1.0f) outR = -1.0f;

    dacBufL[bufIdx][i] = (uint16_t)((outL + 1.0f) * 2047.5f);
    dacBufR[bufIdx][i] = (uint16_t)((outR + 1.0f) * 2047.5f);

  }

}

bool dmaCallbackL(unsigned int channel, unsigned int sequenceNo, void *userParam) {

  readyBufIdx = (sequenceNo & 1) ? 0 : 1;
  needNextBlock = true;
  return true;

}

void setupVDAC_PRS_Mode() {

  CMU_ClockEnable(cmuClock_VDAC0, true);
  CMU_ClockEnable(cmuClock_GPIO, true);
  CMU_ClockEnable(cmuClock_PRS, true);

  GPIO_PinModeSet(gpioPortC, 0, gpioModeDisabled, 0);
  GPIO_PinModeSet(gpioPortC, 2, gpioModeDisabled, 0);
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN0_VDAC0CH0;
  GPIO->CDBUSALLOC |= GPIO_CDBUSALLOC_CDEVEN1_VDAC0CH1;

  PRS_SourceAsyncSignalSet(PRS_CH_TIMER, PRS_ASYNC_CH_CTRL_SOURCESEL_TIMER2, PRS_TIMER2_OF);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH0);
  PRS_ConnectConsumer(PRS_CH_TIMER, prsTypeAsync, prsConsumerVDAC0_ASYNCTRIGCH1);

  VDAC_Init_TypeDef vdacInit = VDAC_INIT_DEFAULT;
  vdacInit.prescaler = VDAC_PrescaleCalc(VDAC0, 1000000);
  vdacInit.reference = vdacRef2V5;
  VDAC_Init(VDAC0, &vdacInit);

  VDAC_InitChannel_TypeDef vdacCh0Init = VDAC_INITCHANNEL_DEFAULT;
  vdacCh0Init.enable = true;
  vdacCh0Init.mainOutEnable = false;
  vdacCh0Init.auxOutEnable = true;
  vdacCh0Init.port = vdacChPortC;
  vdacCh0Init.pin = 0;
  vdacCh0Init.trigMode = vdacTrigModeAsyncPrs;
  VDAC_InitChannel(VDAC0, &vdacCh0Init, 0);

  VDAC_InitChannel_TypeDef vdacCh1Init = VDAC_INITCHANNEL_DEFAULT;
  vdacCh1Init.enable = true;
  vdacCh1Init.mainOutEnable = false;
  vdacCh1Init.auxOutEnable = true;
  vdacCh1Init.port = vdacChPortC;
  vdacCh1Init.pin = 2;
  vdacCh1Init.trigMode = vdacTrigModeAsyncPrs;
  VDAC_InitChannel(VDAC0, &vdacCh1Init, 1);

  VDAC_Enable(VDAC0, 0, true);
  VDAC_Enable(VDAC0, 1, true);

}

void setupDMA_PingPong() {

  DMADRV_Init();
  DMADRV_AllocateChannel(&dmaChL, NULL);
  DMADRV_AllocateChannel(&dmaChR, NULL);

  LDMA_TransferCfg_t periTransferL = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH0REQ);
  LDMA_TransferCfg_t periTransferR = LDMA_TRANSFER_CFG_PERIPHERAL(ldmaPeripheralSignal_VDAC0CH1REQ);

  descL[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufL[0][0], &VDAC0->CH0F, BLOCK_SIZE, 1);
  descL[0].xfer.size = ldmaCtrlSizeHalf;
  descL[0].xfer.doneIfs = 1;

  descL[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufL[1][0], &VDAC0->CH0F, BLOCK_SIZE, -1);
  descL[1].xfer.size = ldmaCtrlSizeHalf;
  descL[1].xfer.doneIfs = 1;

  descR[0] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufR[0][0], &VDAC0->CH1F, BLOCK_SIZE, 1);
  descR[0].xfer.size = ldmaCtrlSizeHalf;
  descR[0].xfer.doneIfs = 0;

  descR[1] = (LDMA_Descriptor_t)LDMA_DESCRIPTOR_LINKREL_M2P_BYTE(
      &dacBufR[1][0], &VDAC0->CH1F, BLOCK_SIZE, -1);
  descR[1].xfer.size = ldmaCtrlSizeHalf;
  descR[1].xfer.doneIfs = 0;

  DMADRV_LdmaStartTransfer(dmaChL, &periTransferL, &descL[0], dmaCallbackL, NULL);
  DMADRV_LdmaStartTransfer(dmaChR, &periTransferR, &descR[0], NULL, NULL);

}

void setupTimer_PRS() {

  CMU_ClockEnable(cmuClock_TIMER2, true);
  TIMER_Init_TypeDef timerInit = TIMER_INIT_DEFAULT;
  timerInit.enable = false;
  TIMER_Init(TIMER2, &timerInit);

  uint32_t topValue = (CMU_ClockFreqGet(cmuClock_TIMER2) / SAMPLE_RATE) - 1;
  TIMER_TopSet(TIMER2, topValue);
  TIMER_Enable(TIMER2, true);

}

void setup() {

  sli_mvp_init();
  init_hardware_entropy();

  setupMVP_RNN();
  renderBlockMVP(0);
  renderBlockMVP(1);
  setupVDAC_PRS_Mode();
  setupDMA_PingPong();
  setupTimer_PRS();

}

void loop() {

  if (needNextBlock) {
    needNextBlock = false;
    renderBlockMVP(readyBufIdx);
  }

}